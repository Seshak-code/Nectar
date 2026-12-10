//! Reads what Vulkan Video's H.264 decoding needs from a stream, as the decoding hardware leaves parameter
//! sets and picture order to the program: the sequence and picture parameter sets, and of each picture
//! where its slices start, whether it's a key frame, its frame_num and its picture order.
//!
//! Only as much of H.264 as video_encode.rs writes, and what a stream like it could hold: progressive
//! frames, 4:2:0, no scaling lists, no HRD parameters, one slice group. Anything else is refused rather
//! than guessed at, and the caller falls back to another decoder.
//!
//! Written from the H.264 specification (ITU-T H.264, clauses 7.3 and 8.2.1).

use crate::h264::{
    StdVideoH264PictureParameterSet, StdVideoH264SequenceParameterSet, StdVideoH264SequenceParameterSetVui, PPS_DEBLOCKING_FILTER_CONTROL_PRESENT,
    PPS_ENTROPY_CODING_MODE, PPS_TRANSFORM_8X8_MODE, SPS_DIRECT_8X8_INFERENCE, SPS_FRAME_CROPPING, SPS_FRAME_MBS_ONLY, SPS_VUI_PARAMETERS_PRESENT,
    VUI_BITSTREAM_RESTRICTION, VUI_COLOR_DESCRIPTION_PRESENT, VUI_VIDEO_FULL_RANGE, VUI_VIDEO_SIGNAL_TYPE_PRESENT,
};

// The flags of h264.rs that only parsing needs
const SPS_QPPRIME_Y_ZERO_TRANSFORM_BYPASS: u32 = 1 << 12;
const SPS_GAPS_IN_FRAME_NUM_ALLOWED: u32 = 1 << 11;
const SPS_DELTA_PIC_ORDER_ALWAYS_ZERO: u32 = 1 << 9;
const SPS_MB_ADAPTIVE_FRAME_FIELD: u32 = 1 << 7;
const VUI_ASPECT_RATIO_INFO_PRESENT: u32 = 1 << 0;
const VUI_OVERSCAN_INFO_PRESENT: u32 = 1 << 1;
const VUI_OVERSCAN_APPROPRIATE: u32 = 1 << 2;
const VUI_CHROMA_LOC_INFO_PRESENT: u32 = 1 << 6;
const VUI_TIMING_INFO_PRESENT: u32 = 1 << 7;
const VUI_FIXED_FRAME_RATE: u32 = 1 << 8;
const PPS_REDUNDANT_PIC_CNT_PRESENT: u32 = 1 << 1;
const PPS_CONSTRAINED_INTRA_PRED: u32 = 1 << 2;
const PPS_WEIGHTED_PRED: u32 = 1 << 4;
const PPS_BOTTOM_FIELD_PIC_ORDER_IN_FRAME_PRESENT: u32 = 1 << 5;

pub const NAL_SLICE: u8 = 1;
pub const NAL_IDR_SLICE: u8 = 5;
pub const NAL_SPS: u8 = 7;
pub const NAL_PPS: u8 = 8;

/// Why a stream can't be read here
pub type Refused = &'static str;

/// A NAL unit: where its start code begins in the stream, and its bytes after the start code
#[derive(Clone, Copy, Debug)]
pub struct Nal<'a> {
    pub at: usize,
    pub kind: u8,
    pub ref_idc: u8,
    pub bytes: &'a [u8],
}

/// The NAL units of an Annex B byte stream
pub fn nal_units(stream: &[u8]) -> Vec<Nal<'_>> {
    // Each start code: where it begins, and where the unit after it does
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 <= stream.len() {
        if stream[i] == 0 && stream[i + 1] == 0 && stream[i + 2] == 1 {
            let begins = if i > 0 && stream[i - 1] == 0 { i - 1 } else { i };
            starts.push((begins, i + 3));
            i += 3;
        } else {
            i += 1;
        }
    }
    let mut units = Vec::with_capacity(starts.len());
    for (index, &(at, from)) in starts.iter().enumerate() {
        let mut to = starts.get(index + 1).map_or(stream.len(), |&(next, _)| next);
        // Zero bytes before the next start code belong to neither unit
        while to > from && stream[to - 1] == 0 {
            to -= 1;
        }
        if from < to {
            let header = stream[from];
            units.push(Nal { at, kind: header & 0x1F, ref_idc: (header >> 5) & 3, bytes: &stream[from..to] });
        }
    }
    units
}

/// A unit's payload without its header, with the bytes that stop it looking like a start code taken out
pub fn payload(nal: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(nal.len());
    let mut zeros = 0;
    for &byte in &nal[1..] {
        if zeros >= 2 && byte == 3 {
            zeros = 0;
            continue;
        }
        zeros = if byte == 0 { zeros + 1 } else { 0 };
        out.push(byte);
    }
    out
}

struct Bits<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Bits<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Bits { bytes, at: 0 }
    }

    fn bit(&mut self) -> Result<u32, Refused> {
        let byte = *self.bytes.get(self.at / 8).ok_or("the unit ends too soon")?;
        let bit = (byte >> (7 - self.at % 8)) & 1;
        self.at += 1;
        Ok(bit as u32)
    }

    fn u(&mut self, count: u32) -> Result<u32, Refused> {
        let mut value = 0;
        for _ in 0..count {
            value = value << 1 | self.bit()?;
        }
        Ok(value)
    }

    fn flag(&mut self) -> Result<bool, Refused> {
        Ok(self.bit()? == 1)
    }

    /// ue(v)
    fn ue(&mut self) -> Result<u32, Refused> {
        let mut zeros = 0;
        while self.bit()? == 0 {
            zeros += 1;
            if zeros > 31 {
                return Err("a number too long to be one");
            }
        }
        Ok(((1u64 << zeros) - 1 + self.u(zeros)? as u64) as u32)
    }

    /// se(v)
    fn se(&mut self) -> Result<i32, Refused> {
        let code = self.ue()? as i64;
        Ok(if code % 2 == 1 { ((code + 1) / 2) as i32 } else { -(code / 2) as i32 })
    }

    /// Whether anything comes before the stop bit that ends the payload
    fn more_data(&self) -> bool {
        let Some(last) = self.bytes.iter().rposition(|&byte| byte != 0) else { return false };
        let stop = last * 8 + 7 - self.bytes[last].trailing_zeros() as usize;
        self.at < stop
    }
}

/// A sequence parameter set, with its VUI where the parameter set points at it
#[derive(Clone)]
pub struct Sps {
    pub sps: StdVideoH264SequenceParameterSet,
    pub vui: Box<StdVideoH264SequenceParameterSetVui>,
}

impl Sps {
    /// The parameter set as Vulkan takes it, pointing at its VUI
    pub fn std(&self) -> StdVideoH264SequenceParameterSet {
        let mut sps = self.sps;
        if sps.flags & SPS_VUI_PARAMETERS_PRESENT != 0 {
            sps.pSequenceParameterSetVui = &*self.vui;
        }
        sps
    }

    pub fn max_frame_num(&self) -> u32 {
        1 << (self.sps.log2_max_frame_num_minus4 as u32 + 4)
    }

    /// The picture's size in whole macroblocks, and as cropped
    pub fn coded_size(&self) -> (u32, u32) {
        ((self.sps.pic_width_in_mbs_minus1 + 1) * 16, (self.sps.pic_height_in_map_units_minus1 + 1) * 16)
    }
}

pub fn parse_sps(payload: &[u8]) -> Result<Sps, Refused> {
    let mut b = Bits::new(payload);
    // A zeroed structure is a valid one, pointers null among it
    let mut sps: StdVideoH264SequenceParameterSet = unsafe { std::mem::zeroed() };
    let mut vui: StdVideoH264SequenceParameterSetVui = unsafe { std::mem::zeroed() };
    sps.profile_idc = b.u(8)?;
    // The constraint flags are the low six bits of the flags
    let constraints = b.u(8)?;
    for bit in 0..6 {
        if constraints & (0x80 >> bit) != 0 {
            sps.flags |= 1 << bit;
        }
    }
    sps.level_idc = level_enum(b.u(8)?);
    sps.seq_parameter_set_id = b.ue()? as u8;
    sps.chroma_format_idc = 1;
    if matches!(sps.profile_idc, 100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135) {
        sps.chroma_format_idc = b.ue()?;
        if sps.chroma_format_idc == 3 && b.flag()? {
            return Err("separate colour planes");
        }
        sps.bit_depth_luma_minus8 = b.ue()? as u8;
        sps.bit_depth_chroma_minus8 = b.ue()? as u8;
        if b.flag()? {
            sps.flags |= SPS_QPPRIME_Y_ZERO_TRANSFORM_BYPASS;
        }
        if b.flag()? {
            return Err("scaling lists");
        }
    }
    sps.log2_max_frame_num_minus4 = b.ue()? as u8;
    sps.pic_order_cnt_type = b.ue()?;
    match sps.pic_order_cnt_type {
        0 => sps.log2_max_pic_order_cnt_lsb_minus4 = b.ue()? as u8,
        1 => return Err("picture order count type 1"),
        2 => {}
        _ => return Err("an unknown picture order count type"),
    }
    sps.max_num_ref_frames = b.ue()? as u8;
    if b.flag()? {
        sps.flags |= SPS_GAPS_IN_FRAME_NUM_ALLOWED;
    }
    sps.pic_width_in_mbs_minus1 = b.ue()?;
    sps.pic_height_in_map_units_minus1 = b.ue()?;
    if b.flag()? {
        sps.flags |= SPS_FRAME_MBS_ONLY;
    } else {
        return Err("fields");
    }
    if b.flag()? {
        sps.flags |= SPS_DIRECT_8X8_INFERENCE;
    }
    if b.flag()? {
        sps.flags |= SPS_FRAME_CROPPING;
        sps.frame_crop_left_offset = b.ue()?;
        sps.frame_crop_right_offset = b.ue()?;
        sps.frame_crop_top_offset = b.ue()?;
        sps.frame_crop_bottom_offset = b.ue()?;
    }
    if b.flag()? {
        sps.flags |= SPS_VUI_PARAMETERS_PRESENT;
        parse_vui(&mut b, &mut vui)?;
    }
    if sps.chroma_format_idc != 1 || sps.bit_depth_luma_minus8 != 0 || sps.bit_depth_chroma_minus8 != 0 {
        return Err("not 8-bit 4:2:0");
    }
    let _ = (SPS_DELTA_PIC_ORDER_ALWAYS_ZERO, SPS_MB_ADAPTIVE_FRAME_FIELD);
    Ok(Sps { sps, vui: Box::new(vui) })
}

fn parse_vui(b: &mut Bits, vui: &mut StdVideoH264SequenceParameterSetVui) -> Result<(), Refused> {
    if b.flag()? {
        vui.flags |= VUI_ASPECT_RATIO_INFO_PRESENT;
        vui.aspect_ratio_idc = b.u(8)?;
        if vui.aspect_ratio_idc == 255 {
            vui.sar_width = b.u(16)? as u16;
            vui.sar_height = b.u(16)? as u16;
        }
    }
    if b.flag()? {
        vui.flags |= VUI_OVERSCAN_INFO_PRESENT;
        if b.flag()? {
            vui.flags |= VUI_OVERSCAN_APPROPRIATE;
        }
    }
    if b.flag()? {
        vui.flags |= VUI_VIDEO_SIGNAL_TYPE_PRESENT;
        vui.video_format = b.u(3)? as u8;
        if b.flag()? {
            vui.flags |= VUI_VIDEO_FULL_RANGE;
        }
        if b.flag()? {
            vui.flags |= VUI_COLOR_DESCRIPTION_PRESENT;
            vui.colour_primaries = b.u(8)? as u8;
            vui.transfer_characteristics = b.u(8)? as u8;
            vui.matrix_coefficients = b.u(8)? as u8;
        }
    }
    if b.flag()? {
        vui.flags |= VUI_CHROMA_LOC_INFO_PRESENT;
        vui.chroma_sample_loc_type_top_field = b.ue()? as u8;
        vui.chroma_sample_loc_type_bottom_field = b.ue()? as u8;
    }
    if b.flag()? {
        vui.flags |= VUI_TIMING_INFO_PRESENT;
        vui.num_units_in_tick = b.u(32)?;
        vui.time_scale = b.u(32)?;
        if b.flag()? {
            vui.flags |= VUI_FIXED_FRAME_RATE;
        }
    }
    let nal_hrd = b.flag()?;
    let vcl_hrd = b.flag()?;
    if nal_hrd || vcl_hrd {
        return Err("HRD parameters");
    }
    // pic_struct_present_flag
    b.flag()?;
    if b.flag()? {
        vui.flags |= VUI_BITSTREAM_RESTRICTION;
        // motion_vectors_over_pic_boundaries_flag, then max_bytes_per_pic_denom, max_bits_per_mb_denom and
        // the two log2_max_mv_length
        b.flag()?;
        for _ in 0..4 {
            b.ue()?;
        }
        vui.max_num_reorder_frames = b.ue()? as u8;
        vui.max_dec_frame_buffering = b.ue()? as u8;
    }
    Ok(())
}

/// The level as Vulkan's StdVideoH264LevelIdc counts them, from the level_idc in the stream
fn level_enum(level_idc: u32) -> u32 {
    const LEVELS: [u32; 19] = [10, 11, 12, 13, 20, 21, 22, 30, 31, 32, 40, 41, 42, 50, 51, 52, 60, 61, 62];
    LEVELS.iter().position(|&level| level == level_idc).unwrap_or(LEVELS.len() - 1) as u32
}

pub fn parse_pps(payload: &[u8]) -> Result<StdVideoH264PictureParameterSet, Refused> {
    let mut b = Bits::new(payload);
    let mut pps: StdVideoH264PictureParameterSet = unsafe { std::mem::zeroed() };
    pps.pic_parameter_set_id = b.ue()? as u8;
    pps.seq_parameter_set_id = b.ue()? as u8;
    if b.flag()? {
        pps.flags |= PPS_ENTROPY_CODING_MODE;
    }
    if b.flag()? {
        pps.flags |= PPS_BOTTOM_FIELD_PIC_ORDER_IN_FRAME_PRESENT;
    }
    if b.ue()? != 0 {
        return Err("slice groups");
    }
    pps.num_ref_idx_l0_default_active_minus1 = b.ue()? as u8;
    pps.num_ref_idx_l1_default_active_minus1 = b.ue()? as u8;
    if b.flag()? {
        pps.flags |= PPS_WEIGHTED_PRED;
    }
    pps.weighted_bipred_idc = b.u(2)?;
    pps.pic_init_qp_minus26 = b.se()? as i8;
    pps.pic_init_qs_minus26 = b.se()? as i8;
    pps.chroma_qp_index_offset = b.se()? as i8;
    if b.flag()? {
        pps.flags |= PPS_DEBLOCKING_FILTER_CONTROL_PRESENT;
    }
    if b.flag()? {
        pps.flags |= PPS_CONSTRAINED_INTRA_PRED;
    }
    if b.flag()? {
        pps.flags |= PPS_REDUNDANT_PIC_CNT_PRESENT;
    }
    pps.second_chroma_qp_index_offset = pps.chroma_qp_index_offset;
    if b.more_data() {
        if b.flag()? {
            pps.flags |= PPS_TRANSFORM_8X8_MODE;
        }
        if b.flag()? {
            return Err("scaling lists");
        }
        pps.second_chroma_qp_index_offset = b.se()? as i8;
    }
    Ok(pps)
}

/// What a picture's first slice header says that decoding needs
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SliceHeader {
    pub first_mb: u32,
    pub slice_type: u32,
    pub pps_id: u8,
    pub frame_num: u32,
    pub idr_pic_id: u32,
    pub poc_lsb: u32,
}

pub fn parse_slice_header(nal: &Nal, sps: &Sps, pps_id_of_sps: impl Fn(u8) -> bool) -> Result<SliceHeader, Refused> {
    let payload = payload(nal.bytes);
    // The header is near the start, so a short part does
    let mut b = Bits::new(&payload[..payload.len().min(64)]);
    let first_mb = b.ue()?;
    let slice_type = b.ue()? % 5;
    let pps_id = b.ue()? as u8;
    if !pps_id_of_sps(pps_id) {
        return Err("a slice of a picture parameter set not seen");
    }
    let frame_num = b.u(sps.sps.log2_max_frame_num_minus4 as u32 + 4)?;
    let idr_pic_id = if nal.kind == NAL_IDR_SLICE { b.ue()? } else { 0 };
    let poc_lsb = if sps.sps.pic_order_cnt_type == 0 { b.u(sps.sps.log2_max_pic_order_cnt_lsb_minus4 as u32 + 4)? } else { 0 };
    Ok(SliceHeader { first_mb, slice_type, pps_id, frame_num, idr_pic_id, poc_lsb })
}

/// A picture to decode
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picture {
    pub idr: bool,
    pub reference: bool,
    pub intra: bool,
    pub sps_id: u8,
    pub pps_id: u8,
    pub frame_num: u32,
    pub idr_pic_id: u32,
    pub poc: i32,
    /// Where each slice starts in the frame's bytes, start code and all
    pub slice_offsets: Vec<u32>,
}

/// Reads a stream frame by frame, keeping the parameter sets and what picture order counting needs
#[derive(Default)]
pub struct Reader {
    pub sps: Vec<Sps>,
    pub pps: Vec<StdVideoH264PictureParameterSet>,
    /// Picture order: frame_num and its offset for type 2, and the last reference picture's for type 0
    previous_frame_num: u32,
    frame_num_offset: u32,
    previous_poc_msb: i32,
    previous_poc_lsb: u32,
    /// New parameter sets came with the last frame
    pub parameters_changed: bool,
}

impl Reader {
    /// The picture in one frame's bytes, with any parameter sets before it taken in
    pub fn frame(&mut self, stream: &[u8]) -> Result<Picture, Refused> {
        self.parameters_changed = false;
        let mut picture: Option<Picture> = None;
        for nal in nal_units(stream) {
            match nal.kind {
                NAL_SPS => {
                    let sps = parse_sps(&payload(nal.bytes))?;
                    self.sps.retain(|known| known.sps.seq_parameter_set_id != sps.sps.seq_parameter_set_id);
                    self.sps.push(sps);
                    self.parameters_changed = true;
                }
                NAL_PPS => {
                    let pps = parse_pps(&payload(nal.bytes))?;
                    self.pps.retain(|known| known.pic_parameter_set_id != pps.pic_parameter_set_id);
                    self.pps.push(pps);
                    self.parameters_changed = true;
                }
                NAL_SLICE | NAL_IDR_SLICE => {
                    if let Some(picture) = &mut picture {
                        picture.slice_offsets.push(nal.at as u32);
                        continue;
                    }
                    let pps_ids: Vec<(u8, u8)> = self.pps.iter().map(|pps| (pps.pic_parameter_set_id, pps.seq_parameter_set_id)).collect();
                    // The first slice says which picture parameter set, and through it which sequence one
                    let peek = {
                        let payload = payload(nal.bytes);
                        let mut b = Bits::new(&payload[..payload.len().min(16)]);
                        b.ue()?;
                        b.ue()?;
                        b.ue()? as u8
                    };
                    let &(_, sps_id) = pps_ids.iter().find(|(pps_id, _)| *pps_id == peek).ok_or("a slice before its parameter sets")?;
                    let sps = self.sps.iter().find(|sps| sps.sps.seq_parameter_set_id == sps_id).cloned().ok_or("a slice before its sequence parameter set")?;
                    let header = parse_slice_header(&nal, &sps, |id| pps_ids.iter().any(|(pps_id, _)| *pps_id == id))?;
                    let idr = nal.kind == NAL_IDR_SLICE;
                    let reference = nal.ref_idc != 0;
                    let poc = self.picture_order(&sps, idr, reference, header.frame_num, header.poc_lsb);
                    picture = Some(Picture {
                        idr,
                        reference,
                        intra: header.slice_type == 2 || header.slice_type == 4,
                        sps_id,
                        pps_id: header.pps_id,
                        frame_num: header.frame_num,
                        idr_pic_id: header.idr_pic_id,
                        poc,
                        slice_offsets: vec![nal.at as u32],
                    });
                }
                _ => {}
            }
        }
        picture.ok_or("no picture in the frame")
    }

    /// Clause 8.2.1, for frames
    fn picture_order(&mut self, sps: &Sps, idr: bool, reference: bool, frame_num: u32, poc_lsb: u32) -> i32 {
        match sps.sps.pic_order_cnt_type {
            0 => {
                let max_lsb = 1i32 << (sps.sps.log2_max_pic_order_cnt_lsb_minus4 as u32 + 4);
                if idr {
                    self.previous_poc_msb = 0;
                    self.previous_poc_lsb = 0;
                }
                let (lsb, previous) = (poc_lsb as i32, self.previous_poc_lsb as i32);
                let msb = if lsb < previous && previous - lsb >= max_lsb / 2 {
                    self.previous_poc_msb + max_lsb
                } else if lsb > previous && lsb - previous > max_lsb / 2 {
                    self.previous_poc_msb - max_lsb
                } else {
                    self.previous_poc_msb
                };
                if reference {
                    self.previous_poc_msb = msb;
                    self.previous_poc_lsb = poc_lsb;
                }
                msb + lsb
            }
            _ => {
                let offset = if idr {
                    0
                } else if self.previous_frame_num > frame_num {
                    self.frame_num_offset + sps.max_frame_num()
                } else {
                    self.frame_num_offset
                };
                self.frame_num_offset = offset;
                self.previous_frame_num = frame_num;
                if idr { 0 } else { 2 * (offset + frame_num) as i32 - if reference { 0 } else { 1 } }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY: &[u8] = include_bytes!("../tests/video/key.h264");
    const NEXT: &[u8] = include_bytes!("../tests/video/next.h264");

    #[test]
    fn units_are_found_and_unescaped() {
        let stream = [0, 0, 0, 1, 0x67, 1, 2, 0, 0, 1, 0x68, 0, 0, 3, 1, 0, 0, 0, 1, 0x65, 9];
        let units = nal_units(&stream);
        assert_eq!(units.iter().map(|nal| (nal.at, nal.kind)).collect::<Vec<_>>(), vec![(0, 7), (7, 8), (15, 5)]);
        assert_eq!(payload(units[1].bytes), vec![0, 0, 1]);
        let mut b = Bits::new(&[0b0100_0101, 0b0100_0000]);
        // 1 as ue is 010, then 4 as ue is 00101, then se 1 is 010
        assert_eq!((b.ue().unwrap(), b.ue().unwrap(), b.se().unwrap()), (1, 4, 1));
    }

    #[test]
    fn our_encoders_stream_reads_back() {
        let mut reader = Reader::default();
        let key = reader.frame(KEY).unwrap();
        assert!(reader.parameters_changed);
        let sps = &reader.sps[0];
        // 323x243, so 336x256 in whole blocks, cropped by 6 pairs of pixels each way
        assert_eq!(sps.sps.profile_idc, 100);
        assert_eq!(sps.coded_size(), (336, 256));
        assert!(sps.sps.flags & SPS_FRAME_CROPPING != 0);
        assert_eq!((sps.sps.frame_crop_right_offset, sps.sps.frame_crop_bottom_offset), (6, 6));
        assert_eq!(sps.sps.pic_order_cnt_type, 2);
        assert!(sps.vui.flags & VUI_VIDEO_FULL_RANGE != 0);
        assert_eq!(sps.vui.matrix_coefficients, 1);
        assert_eq!(sps.vui.max_num_reorder_frames, 0);
        assert!(key.idr && key.reference && key.intra);
        assert_eq!((key.frame_num, key.poc), (0, 0));
        assert_eq!(key.slice_offsets.len(), 1);
        let next = reader.frame(NEXT).unwrap();
        assert!(!reader.parameters_changed);
        assert!(!next.idr && next.reference && !next.intra);
        assert_eq!((next.frame_num, next.poc), (1, 2));
        assert_eq!(next.slice_offsets, vec![0]);
    }

    #[test]
    fn picture_order_goes_on_past_frame_num_wrapping() {
        let mut reader = Reader::default();
        reader.frame(KEY).unwrap();
        let sps = reader.sps[0].clone();
        let max = sps.max_frame_num();
        let mut last = 0;
        for count in 1..(max + 5) {
            let poc = reader.picture_order(&sps, false, true, count % max, 0);
            assert_eq!(poc, 2 * count as i32);
            assert!(poc > last);
            last = poc;
        }
    }
}
