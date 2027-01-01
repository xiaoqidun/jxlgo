// Copyright 2026-2027 肖其顿 (XIAO QI DUN)
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package jxlgo

import (
	"context"
	"image"
	"io"
	"math"
	"math/bits"
	"sort"
)

// Encode 将标准库image.Image编码为JXL并写入w，opts为nil时默认采用有损VarDCT编码（Distance=1.0），需无损请设Lossless为true
// 入参: w 输出写入器, m 标准库图像, opts 编码选项（Quality为0表示未设置）
// 返回: error 编码或写入错误
func Encode(w io.Writer, m image.Image, opts *EncodeOptions) error {
	return EncodeContext(context.Background(), w, m, opts)
}

// EncodeContext 使用Context将标准库image.Image编码为JXL并写入w，opts为nil时默认采用有损VarDCT编码（Distance=1.0）
// 入参: ctx 取消与超时控制Context, w 输出写入器, m 标准库图像, opts 编码选项（Quality为0表示未设置）
// 返回: error 编码或写入错误
func EncodeContext(ctx context.Context, w io.Writer, m image.Image, opts *EncodeOptions) error {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return err
	}
	if w == nil || m == nil {
		return formatErr("encoder", "nil writer or image")
	}
	var o EncodeOptions
	if opts != nil {
		o = *opts
	}
	if err := validateEncodeOptions(o); err != nil {
		return err
	}
	b := m.Bounds()
	if b.Dx() <= 0 || b.Dy() <= 0 {
		return formatErr("raster", "empty image bounds")
	}
	up := resolveUpsampling(o.Upsampling)
	limW, limH := uint64(b.Dx()), uint64(b.Dy())
	if o.AlreadyDownsampled && up > 1 {
		limW *= uint64(up)
		limH *= uint64(up)
	}
	if err := checkLimitsPixels(o.Limits, limW, limH); err != nil {
		return err
	}
	if err := checkCanvasMemoryLimit(o.Limits, limW, limH, 4, "encoder raster buffer"); err != nil {
		return err
	}
	wantIntOnly := (o.Lossless || o.Modular || (o.Quality >= 100 && o.Distance == 0)) &&
		!o.ModularXYB && o.ChromaSubsampling == ChromaSubsamplingNone && !o.PremultiplyAlpha && (!o.DiscardInvisible || o.Lossless)
	r, err := rasterFromImageMode(m, !wantIntOnly, wantIntOnly)
	if err != nil {
		return err
	}
	return EncodeRaster(ctx, w, r, opts)
}

// EncodeRaster 将高精度Raster编码为JXL裸码流或容器并写入w，opts为nil时默认采用有损VarDCT编码（Distance=1.0）
// 入参: ctx 取消与超时控制Context, w 输出写入器, raster 待编码光栅图像, opts 编码选项（Quality为0表示未设置）
// 返回: error 编码或写入错误
func EncodeRaster(ctx context.Context, w io.Writer, raster *Raster, opts *EncodeOptions) error {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return err
	}
	if w == nil || raster == nil {
		return formatErr("encoder", "nil writer or raster")
	}
	if err := validateRasterForEncode(raster); err != nil {
		return err
	}
	var o EncodeOptions
	if opts != nil {
		o = *opts
	}
	if err := validateEncodeOptions(o); err != nil {
		return err
	}
	up := resolveUpsampling(o.Upsampling)
	limW, limH := uint64(raster.Width), uint64(raster.Height)
	if o.AlreadyDownsampled && up > 1 {
		limW *= uint64(up)
		limH *= uint64(up)
	}
	if err := checkLimitsPixels(o.Limits, limW, limH); err != nil {
		return err
	}
	totalCh := uint64(raster.ColorChannels + len(raster.ExtraChannels))
	if err := checkCanvasMemoryLimit(o.Limits, limW, limH, totalCh, "encoder raster buffer"); err != nil {
		return err
	}
	useModular := shouldUseModular(raster, o)
	useXYB := shouldUseXYB(raster, o, useModular)
	needFloat := !useModular || useXYB || o.ChromaSubsampling != ChromaSubsamplingNone || o.PremultiplyAlpha || (o.DiscardInvisible && !o.Lossless && !(o.Distance == 0 && o.Quality >= 100))
	if needFloat {
		raster = ensureFloatPlanes(raster)
	}
	raster = prepareRasterForEncode(raster, o)
	var cs []byte
	var hdr *codestreamHeader
	var err error
	if useModular {
		cs, hdr, err = encodeModularCodestream(ctx, raster, o)
	} else {
		cs, hdr, err = encodeVarDCTCodestream(ctx, raster, o)
	}
	if err != nil {
		return err
	}
	exceedsL5 := (useModular && resolveGroupSizeShift(o) > 1) || (!useModular && o.ProgressiveDC > 2) || len(o.Splines) > 10000
	if !exceedsL5 && len(o.Patches) > 0 {
		maxPatchesL5 := min(uint64(65536), uint64(1024)+(uint64(hdr.width)*uint64(hdr.height))/4)
		if uint64(len(o.Patches)) > maxPatchesL5 {
			exceedsL5 = true
		}
	}
	if !exceedsL5 && len(o.Splines) > 0 {
		totalPts := 0
		for _, sp := range o.Splines {
			totalPts += len(sp.Points)
		}
		if totalPts > 1<<20 {
			exceedsL5 = true
		}
	}
	return writeEncodedOutput(w, cs, hdr, nil, o, exceedsL5)
}

// EncodeBuffer 将交错像素缓冲区编码为JXL裸码流或容器并写入w
// 入参: ctx 取消与超时控制Context, w 输出写入器, src 源交错像素缓冲, opts 编码选项
// 返回: error 转换、编码或写入错误
func EncodeBuffer(ctx context.Context, w io.Writer, src *PixelBuffer, opts *EncodeOptions) error {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return err
	}
	if w == nil || src == nil {
		return formatErr("encoder", "nil writer or pixel buffer")
	}
	var o EncodeOptions
	if opts != nil {
		o = *opts
	}
	if err := validateEncodeOptions(o); err != nil {
		return err
	}
	if src.Width <= 0 || src.Height <= 0 {
		return formatErr("raster", "invalid pixel buffer dimensions")
	}
	up := resolveUpsampling(o.Upsampling)
	limW, limH := uint64(src.Width), uint64(src.Height)
	if o.AlreadyDownsampled && up > 1 {
		limW *= uint64(up)
		limH *= uint64(up)
	}
	if err := checkLimitsPixels(o.Limits, limW, limH); err != nil {
		return err
	}
	if err := checkCanvasMemoryLimit(o.Limits, limW, limH, 4, "encoder raster buffer"); err != nil {
		return err
	}
	r, err := RasterFromBuffer(src)
	if err != nil {
		return err
	}
	return EncodeRaster(ctx, w, r, opts)
}

// EncodeAnimation 将多帧动画或图层序列编码为JXL裸码流或容器并写入w
// 入参: ctx 取消与超时控制Context, w 输出写入器, anim 待编码动画序列, opts 编码选项
// 返回: error 编码或写入错误
func EncodeAnimation(ctx context.Context, w io.Writer, anim *Animation, opts *EncodeOptions) error {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return err
	}
	if w == nil || anim == nil || len(anim.Frames) == 0 {
		return formatErr("encoder", "nil writer or empty animation")
	}
	var o EncodeOptions
	if opts != nil {
		o = *opts
	}
	o = inheritEncodeOptionsFromInfo(o, anim.Info)
	if err := validateEncodeOptions(o); err != nil {
		return err
	}
	metas := make([]*Raster, len(anim.Frames))
	var protoAlpha *ExtraChannelInfo
	protoAlphaIdx := -1
	for i, f := range anim.Frames {
		if err := ctx.Err(); err != nil {
			return err
		}
		if f.Raster != nil {
			if err := validateRasterForEncode(f.Raster); err != nil {
				return err
			}
			m := *f.Raster
			m.Planes = nil
			m.IntPlanes = nil
			m.ExtraChannels = append([]ExtraChannelInfo(nil), f.Raster.ExtraChannels...)
			metas[i] = &m
		} else if f.Image != nil {
			fb := f.Image.Bounds()
			if fb.Dx() <= 0 || fb.Dy() <= 0 {
				return formatErr("raster", "empty image bounds")
			}
			if err := checkLimitsPixels(o.Limits, uint64(fb.Dx()), uint64(fb.Dy())); err != nil {
				return err
			}
			if err := checkCanvasMemoryLimit(o.Limits, uint64(fb.Dx()), uint64(fb.Dy()), 4, "animation frame raster"); err != nil {
				return err
			}
			m, err := inspectImageMeta(f.Image)
			if err != nil {
				return err
			}
			metas[i] = m
		} else {
			return formatErrf("encoder", "frame %d has neither Raster nor Image", i)
		}
		if ai := metas[i].AlphaIndex(); ai >= 0 && protoAlpha == nil {
			ec := metas[i].ExtraChannels[ai]
			protoAlpha = &ec
			protoAlphaIdx = ai
		}
	}
	if protoAlpha != nil {
		for i, m := range metas {
			if m.AlphaIndex() >= 0 {
				continue
			}
			ec := *protoAlpha
			if ec.BitDepth.BitsPerSample == 0 {
				ec.BitDepth = m.BitDepth
				if ec.BitDepth.BitsPerSample == 0 {
					ec.BitDepth = BitDepth{BitsPerSample: 8}
				}
			}
			idx := protoAlphaIdx
			if idx < 0 || idx > len(m.ExtraChannels) {
				idx = len(m.ExtraChannels)
			}
			ex := make([]ExtraChannelInfo, len(m.ExtraChannels)+1)
			copy(ex[:idx], m.ExtraChannels[:idx])
			ex[idx] = ec
			copy(ex[idx+1:], m.ExtraChannels[idx:])
			metas[i].ExtraChannels = ex
		}
	}
	normBD := func(bd BitDepth) BitDepth {
		if bd.BitsPerSample == 0 && !bd.FloatSample {
			return BitDepth{BitsPerSample: 8}
		}
		return bd
	}
	baseBD := normBD(metas[0].BitDepth)
	for i := 1; i < len(metas); i++ {
		if metas[i].ColorChannels != metas[0].ColorChannels || len(metas[i].ExtraChannels) != len(metas[0].ExtraChannels) {
			return formatErrf("encoder", "frame %d channel layout mismatch", i)
		}
		if normBD(metas[i].BitDepth) != baseBD {
			return formatErrf("encoder", "frame %d bit depth mismatch", i)
		}
		for e, ec := range metas[i].ExtraChannels {
			ec0 := metas[0].ExtraChannels[e]
			if ec.Type != ec0.Type || ec.AlphaAssociated != ec0.AlphaAssociated || ec.DimShift != ec0.DimShift {
				return formatErrf("encoder", "frame %d extra channel %d metadata mismatch", i, e)
			}
			if normBD(ec.BitDepth) != normBD(ec0.BitDepth) {
				return formatErrf("encoder", "frame %d extra channel %d bit depth mismatch", i, e)
			}
		}
	}
	frameOpts := make([]EncodeOptions, len(anim.Frames))
	for i, m := range metas {
		frameOpts[i] = mergeFrameEncodeOptions(o, anim.Frames[i].Options)
		if err := validateEncodeOptions(frameOpts[i]); err != nil {
			return err
		}
		if frameOpts[i].PremultiplyAlpha {
			if ai := m.AlphaIndex(); ai >= 0 {
				m.ExtraChannels[ai].AlphaAssociated = true
			}
		}
	}
	canvasW := anim.Info.Width
	canvasH := anim.Info.Height
	if canvasW <= 0 || canvasH <= 0 {
		up0 := resolveUpsampling(frameOpts[0].Upsampling)
		canvasW = metas[0].Width
		canvasH = metas[0].Height
		if frameOpts[0].AlreadyDownsampled && up0 > 1 {
			canvasW *= int(up0)
			canvasH *= int(up0)
		}
	}
	if err := checkLimitsPixels(o.Limits, uint64(canvasW), uint64(canvasH)); err != nil {
		return err
	}
	totalCh := uint64(metas[0].ColorChannels + len(metas[0].ExtraChannels))
	if err := checkCanvasMemoryLimit(o.Limits, uint64(canvasW), uint64(canvasH), totalCh, "encoder animation canvas"); err != nil {
		return err
	}
	useModular := shouldUseModular(metas[0], frameOpts[0])
	useXYB := shouldUseXYB(metas[0], frameOpts[0], useModular)
	for i := 1; i < len(metas) && useXYB; i++ {
		fMod := shouldUseModular(metas[i], frameOpts[i])
		if !shouldUseXYB(metas[i], frameOpts[i], fMod) {
			useXYB = false
		}
	}
	hdr := buildCodestreamHeaderFromRaster(metas[0], o, useXYB)
	hdr.width = uint32(canvasW)
	hdr.height = uint32(canvasH)
	anyAnimTiming := false
	anyTimecode := false
	for _, f := range anim.Frames {
		if f.Duration > 0 || f.Timecode > 0 {
			anyAnimTiming = true
		}
		if f.Timecode > 0 {
			anyTimecode = true
		}
	}
	if anim.Info.HaveAnimation || anim.Info.Animation != (AnimationHeader{}) || anyAnimTiming {
		hdr.haveAnimation = true
		hdr.animation = anim.Info.Animation
		if anyTimecode {
			hdr.animation.HaveTimecodes = true
		}
		if hdr.animation.TPSNumerator == 0 {
			hdr.animation.TPSNumerator = 100
		}
		if hdr.animation.TPSDenominator == 0 {
			hdr.animation.TPSDenominator = 1
		}
	}
	bw := newBitWriter(min(canvasW*canvasH+512, 4<<20))
	if err := writeCodestreamHeader(bw, hdr); err != nil {
		return err
	}
	if hdr.havePreview && o.Preview != nil {
		if err := writePreviewFrame(ctx, bw, o.Preview, hdr, useModular, o); err != nil {
			return err
		}
	}
	nFrames := len(anim.Frames)
	frameCrop := make([]bool, nFrames)
	frameBlend := make([]BlendingInfo, nFrames)
	frameECBlend := make([][]BlendingInfo, nFrames)
	frameSaveRef := make([]uint8, nFrames)
	alphaIdx := metas[0].AlphaIndex()
	numExtra := len(hdr.extraChannels)
	var userLockedSlot [4]bool
	var savedSlot [4]bool
	for i, f := range anim.Frames {
		if f.SaveAsReference > 3 {
			return formatErrf("encoder", "frame %d save_as_reference out of range", i)
		}
		if i < nFrames-1 && f.SaveAsReference > 0 {
			userLockedSlot[f.SaveAsReference] = true
		}
	}
	pickAutoSlot := func() (uint8, bool) {
		for _, s := range [3]uint8{1, 2, 3} {
			if !userLockedSlot[s] {
				return s, true
			}
		}
		return 0, false
	}
	resolveBlend := func(i int, bi BlendingInfo) (BlendingInfo, error) {
		if bi.Source > 3 {
			return bi, formatErrf("encoder", "frame %d blend source out of range", i)
		}
		if (bi.Mode == BlendBlend || bi.Mode == BlendMulAdd) && numExtra > 0 {
			if int(bi.AlphaChannel) >= numExtra {
				return bi, formatErrf("encoder", "frame %d blend alpha channel out of range", i)
			}
			if bi.AlphaChannel == 0 && hdr.extraChannels[0].Type != ExtraChannelAlpha {
				if alphaIdx < 0 {
					return bi, formatErrf("encoder", "frame %d blend requires an alpha channel", i)
				}
				bi.AlphaChannel = uint32(alphaIdx)
			}
		}
		if (frameCrop[i] || bi.Mode != BlendReplace) && i > 0 {
			autoSrc := false
			if bi.Source == 0 && anim.Frames[i-1].Duration > 0 {
				if frameSaveRef[i-1] != 0 {
					bi.Source = frameSaveRef[i-1]
				} else {
					slot, ok := pickAutoSlot()
					if !ok {
						return bi, formatErrf("encoder", "frame %d has no available reference slot for automatic blending", i)
					}
					bi.Source = slot
					autoSrc = true
				}
			}
			if bi.Source != 0 {
				if frameSaveRef[i-1] == 0 && (autoSrc || !savedSlot[bi.Source]) {
					frameSaveRef[i-1] = bi.Source
					savedSlot[bi.Source] = true
				} else if frameSaveRef[i-1] != bi.Source && !savedSlot[bi.Source] {
					return bi, formatErrf("encoder", "frame %d blend references unsaved slot %d conflicting with previous frame slot %d", i, bi.Source, frameSaveRef[i-1])
				}
			}
		}
		return bi, nil
	}
	for i, f := range anim.Frames {
		r := metas[i]
		foUp := resolveUpsampling(frameOpts[i].Upsampling)
		effW, effH := r.Width, r.Height
		if frameOpts[i].AlreadyDownsampled && foUp > 1 {
			effW *= int(foUp)
			effH *= int(foUp)
		}
		frameCrop[i] = f.X0 != 0 || f.Y0 != 0 || effW != canvasW || effH != canvasH
		bi, err := resolveBlend(i, f.Blend)
		if err != nil {
			return err
		}
		frameBlend[i] = bi
		if len(f.ECBlend) > numExtra {
			return formatErrf("encoder", "frame %d extra channel blend count exceeds extra channels", i)
		}
		if numExtra > 0 {
			ecBi := make([]BlendingInfo, numExtra)
			for e := range numExtra {
				srcBi := bi
				if e < len(f.ECBlend) {
					srcBi, err = resolveBlend(i, f.ECBlend[e])
					if err != nil {
						return err
					}
				}
				ecBi[e] = srcBi
			}
			frameECBlend[i] = ecBi
		}
		if i < nFrames-1 && f.SaveAsReference > 0 {
			frameSaveRef[i] = f.SaveAsReference
			savedSlot[f.SaveAsReference] = true
		}
	}
	isKeyCandidate := func(i int) bool {
		if frameCrop[i] || frameBlend[i].Mode != BlendReplace {
			return false
		}
		if len(frameOpts[i].Patches) > 0 || frameOpts[i].UseLFFrame || frameOpts[i].ProgressiveDC > 0 {
			return false
		}
		for _, eb := range frameECBlend[i] {
			if eb.Mode != BlendReplace {
				return false
			}
		}
		if i > 0 {
			var writtenHere [4]bool
			if frameSaveRef[i] != 0 || anim.Frames[i].Duration == 0 {
				writtenHere[frameSaveRef[i]] = true
			}
			for j := i + 1; j < nFrames; j++ {
				if (frameCrop[j] || frameBlend[j].Mode != BlendReplace) && !writtenHere[frameBlend[j].Source] {
					return false
				}
				for _, eb := range frameECBlend[j] {
					if (frameCrop[j] || eb.Mode != BlendReplace) && !writtenHere[eb.Source] {
						return false
					}
				}
				if frameSaveRef[j] != 0 || anim.Frames[j].Duration == 0 {
					writtenHere[frameSaveRef[j]] = true
				}
			}
		}
		return true
	}
	var idxEntries []FrameIndexEntry
	var prevOffset uint64
	var accDur uint64
	var accFrames uint64
	anyExceedsL5 := false
	var invisPixels uint64
	for i, f := range anim.Frames {
		if err := ctx.Err(); err != nil {
			return err
		}
		bw.zeroPadToByte()
		frameOffset := uint64(len(bw.data))
		fo := frameOpts[i]
		frameUseModular := resolveFrameUseModular(metas[i], fo, hdr, useModular)
		needFloat := !frameUseModular || hdr.xybEncoded || fo.ChromaSubsampling != ChromaSubsamplingNone || fo.PremultiplyAlpha || (fo.DiscardInvisible && !fo.Lossless && !(fo.Distance == 0 && fo.Quality >= 100))
		var r *Raster
		if f.Raster != nil {
			r = f.Raster
		} else {
			var err error
			r, err = rasterFromImageMode(f.Image, needFloat, !needFloat)
			if err != nil {
				return err
			}
		}
		if protoAlpha != nil && r.AlphaIndex() < 0 {
			r = insertOpaqueAlpha(r, protoAlphaIdx, *protoAlpha, r.BitDepth)
		}
		if needFloat {
			r = ensureFloatPlanes(r)
		}
		r = prepareRasterForEncode(r, fo)
		isLast := i == nFrames-1
		haveCrop := frameCrop[i]
		blend := frameBlend[i]
		saveRef := frameSaveRef[i]
		fh := buildFrameHeaderForRaster(r, hdr, fo, frameUseModular, isLast, f.Duration, f.Timecode, f.Name, blend, haveCrop, int32(f.X0), int32(f.Y0), saveRef)
		if len(frameECBlend[i]) > 0 {
			fh.ecBlendingInfo = frameECBlend[i]
		}
		patchSlot := uint8(0)
		if len(fo.Patches) > 0 {
			var usedSlots [4]bool
			for j := i; j < nFrames; j++ {
				if frameCrop[j] || frameBlend[j].Mode != BlendReplace {
					usedSlots[frameBlend[j].Source] = true
				}
				for _, eb := range frameECBlend[j] {
					if frameCrop[j] || eb.Mode != BlendReplace {
						usedSlots[eb.Source] = true
					}
				}
			}
			if i > 0 && anim.Frames[i-1].Duration == 0 {
				usedSlots[0] = true
			}
			if usedSlots[0] {
				found := false
				for _, cand := range [3]uint8{3, 2, 1} {
					if !usedSlots[cand] {
						patchSlot = cand
						found = true
						break
					}
				}
				if !found {
					return formatErr("patches", "no free reference slot available for patches")
				}
			}
		}
		atlas, feat, err := buildFeaturesForMainFrame(fo, hdr, fh, patchSlot)
		if err != nil {
			return err
		}
		if atlas != nil {
			if err := writePatchRefFrame(ctx, bw, atlas, hdr, frameUseModular, fo, patchSlot); err != nil {
				return err
			}
		}
		if frameUseModular {
			chans, mcfg := buildModularChannelsAndConfig(r, hdr, fh, fo)
			sections, err := encodeModularFrameSections(ctx, chans, mcfg, fh, hdr, feat, fo.Workers)
			if err != nil {
				return err
			}
			if err := writeFrameWithSections(bw, fh, hdr, sections, fo.CenterFirst, fo.CenterPoint); err != nil {
				return err
			}
		} else {
			if err := encodeVarDCTFrameWithOptionalLF(ctx, bw, r, hdr, fh, fo, feat); err != nil {
				return err
			}
		}
		up := resolveUpsampling(fo.Upsampling)
		effW, effH := uint64(r.Width), uint64(r.Height)
		if fo.AlreadyDownsampled && up > 1 {
			effW *= uint64(up)
			effH *= uint64(up)
		}
		_, framePix := bits.Mul64(effW, effH)
		if streamFrameExceedsLevel5(effW, effH, f.Name, frameUseModular, fo, hdr, f.Duration) {
			anyExceedsL5 = true
		}
		if f.Duration == 0 && i < nFrames-1 {
			nextInvis, carry := bits.Add64(invisPixels, framePix, 0)
			if carry != 0 || nextInvis > 1<<28 {
				anyExceedsL5 = true
			} else {
				invisPixels = nextInvis
			}
		} else {
			invisPixels = 0
		}
		r = nil
		metas[i] = nil
		if o.IncludeIndex && hdr.haveAnimation {
			isVisible := f.Duration > 0 || isLast
			if i == 0 || (isVisible && accFrames > 0 && isKeyCandidate(i)) {
				if len(idxEntries) > 0 {
					idxEntries[len(idxEntries)-1].Duration = accDur
					idxEntries[len(idxEntries)-1].FrameCount = accFrames
				}
				idxEntries = append(idxEntries, FrameIndexEntry{
					OffsetDelta: frameOffset - prevOffset,
				})
				prevOffset = frameOffset
				accDur = 0
				accFrames = 0
			}
			if isVisible {
				accDur += uint64(f.Duration)
				accFrames++
			}
		}
	}
	var fi *FrameIndex
	if o.IncludeIndex && hdr.haveAnimation && len(idxEntries) > 0 {
		idxEntries[len(idxEntries)-1].Duration = accDur
		idxEntries[len(idxEntries)-1].FrameCount = accFrames
		fi = &FrameIndex{
			TNum:    hdr.animation.TPSDenominator,
			TDen:    hdr.animation.TPSNumerator,
			Entries: idxEntries,
		}
	}
	return writeEncodedOutput(w, bw.bytes(), hdr, fi, o, anyExceedsL5)
}

// DistanceFromQuality 按libjxl标准质量曲线将0至100质量分换算为Butteraugli目标失真距离
// 入参: quality 目标质量分（100表示无损距离0，90对应约1.0，低于30按二次曲线增长）
// 返回: float32 对应的Butteraugli失真距离
func DistanceFromQuality(quality float32) float32 {
	q := float64(quality)
	if math.IsNaN(q) {
		return 1.0
	}
	if q >= 100 {
		return 0
	}
	if q < 0 {
		q = 0
	}
	if q >= 30 {
		return float32(0.1 + (100.0-q)*0.09)
	}
	return float32(53.0/3000.0*q*q - 23.0/20.0*q + 25.0)
}

// QualityFromDistance 按libjxl标准质量曲线的解析逆函数将Butteraugli目标失真距离换算为0至100质量分
// 入参: distance 目标Butteraugli失真距离（0表示无损100，1.0对应90，大于等于25对应0）
// 返回: float32 对应的0至100质量分
func QualityFromDistance(distance float32) float32 {
	d := float64(distance)
	if math.IsNaN(d) {
		return 90
	}
	if d <= 0.1 {
		return 100
	}
	if d <= 6.4 {
		q := 100.0 - (d-0.1)/0.09
		if q < 30 {
			q = 30
		}
		return float32(q)
	}
	if d >= 25.0 {
		return 0
	}
	const a = 53.0 / 3000.0
	const b = -23.0 / 20.0
	c := 25.0 - d
	disc := b*b - 4.0*a*c
	if disc < 0 {
		disc = 0
	}
	q := (-b - math.Sqrt(disc)) / (2.0 * a)
	if q < 0 {
		return 0
	}
	if q > 30 {
		return 30
	}
	return float32(q)
}

// validateEncodeOptions 校验EncodeOptions所有数值范围与互斥选项组合
// 入参: o 待校验编码选项
// 返回: error 参数越界或选项组合冲突时返回错误
func validateEncodeOptions(o EncodeOptions) error {
	if math.IsNaN(float64(o.Distance)) || math.IsInf(float64(o.Distance), 0) || o.Distance < 0 {
		return formatErr("encoder", "invalid Distance")
	}
	if math.IsNaN(float64(o.Quality)) || math.IsInf(float64(o.Quality), 0) || o.Quality < 0 || o.Quality > 100 {
		return formatErr("encoder", "Quality must be in range [0, 100]")
	}
	if math.IsNaN(float64(o.AlphaDistance)) || math.IsInf(float64(o.AlphaDistance), 0) || o.AlphaDistance < 0 {
		return formatErr("encoder", "invalid AlphaDistance")
	}
	for _, d := range o.ECDistance {
		if math.IsNaN(float64(d)) || math.IsInf(float64(d), 0) || d < 0 {
			return formatErr("encoder", "invalid ECDistance")
		}
	}
	if o.Lossless && (o.Distance > 0 || (o.Quality > 0 && o.Quality < 100)) {
		return formatErr("encoder", "Lossless cannot be combined with lossy Distance or Quality")
	}
	if o.ChromaSubsampling > ChromaSubsampling420 {
		return formatErr("encoder", "invalid ChromaSubsampling")
	}
	if o.UpsamplingMode > UpsamplingNearest {
		return formatErr("encoder", "invalid UpsamplingMode")
	}
	if math.IsNaN(float64(o.PhotonNoiseISO)) || math.IsInf(float64(o.PhotonNoiseISO), 0) || o.PhotonNoiseISO < 0 {
		return formatErr("encoder", "invalid PhotonNoiseISO")
	}
	if o.PartialCodestreamSize < 0 {
		return formatErr("encoder", "PartialCodestreamSize must be non-negative")
	}
	if o.Effort < 0 || o.Effort > 9 {
		return formatErr("encoder", "Effort must be in range [0, 9]")
	}
	if o.DecodingSpeed < 0 || o.DecodingSpeed > 4 {
		return formatErr("encoder", "DecodingSpeed must be in range [0, 4]")
	}
	if o.BrotliEffort < 0 || o.BrotliEffort > 11 {
		return formatErr("encoder", "BrotliEffort must be in range [0, 11]")
	}
	if o.Workers < 0 {
		return formatErr("encoder", "Workers must be non-negative")
	}
	if o.GroupSize != 0 && o.GroupSize != 128 && o.GroupSize != 256 && o.GroupSize != 512 && o.GroupSize != 1024 {
		return formatErr("encoder", "GroupSize must be 0, 128, 256, 512, or 1024")
	}
	if o.Upsampling != 0 && o.Upsampling != 1 && o.Upsampling != 2 && o.Upsampling != 4 && o.Upsampling != 8 {
		return formatErr("encoder", "Upsampling must be 0, 1, 2, 4, or 8")
	}
	for _, u := range o.ECUpsampling {
		if u != 0 && u != 1 && u != 2 && u != 4 && u != 8 {
			return formatErr("encoder", "ECUpsampling entries must be 0, 1, 2, 4, or 8")
		}
	}
	if o.ProgressiveDC < 0 || o.ProgressiveDC > 4 {
		return formatErr("encoder", "ProgressiveDC must be in range [0, 4]")
	}
	if o.Level != 0 && o.Level != 5 && o.Level != 10 {
		return unsupportedErr("container", "unsupported jxll level")
	}
	if o.Format > FormatContainer {
		return formatErr("encoder", "invalid output Format")
	}
	if o.Format == FormatCodestream {
		if len(o.Exif) > 0 || len(o.Exifs) > 0 || len(o.XML) > 0 || len(o.JUMBF) > 0 || o.IncludeIndex || o.GainMap != nil || len(o.ExtraBoxes) > 0 || o.PartialCodestreamSize > 0 || o.Level == 10 {
			return formatErr("encoder", "FormatCodestream cannot carry container boxes or Level 10 jxll; use FormatUnknown or FormatContainer")
		}
	}
	return nil
}

// inheritEncodeOptionsFromInfo 将Info中未被EncodeOptions显式覆盖的画布色彩与容器元信息合并至编码选项
// 入参: o 原始编码选项, info 图像或动画元信息
// 返回: EncodeOptions 合并继承后的编码选项
func inheritEncodeOptionsFromInfo(o EncodeOptions, info Info) EncodeOptions {
	if o.Orientation == 0 && info.Orientation > OrientationIdentity && info.Orientation <= OrientationRotate90CCW {
		o.Orientation = info.Orientation
	}
	if o.BitDepth.BitsPerSample == 0 && info.BitDepth.BitsPerSample > 0 {
		o.BitDepth = info.BitDepth
	}
	if o.ColorEncoding == nil && info.ColorEncoding != (ColorEncoding{}) {
		ce := info.ColorEncoding
		o.ColorEncoding = &ce
	}
	if len(o.ICCProfile) == 0 && len(info.ICCProfile) > 0 {
		o.ICCProfile = info.ICCProfile
	}
	if o.ToneMapping == nil && info.ToneMapping != (ToneMapping{}) {
		tm := info.ToneMapping
		o.ToneMapping = &tm
	}
	if o.OpsinInverseMatrix == nil && info.OpsinInverseMatrix != (OpsinInverseMatrix{}) {
		om := info.OpsinInverseMatrix
		o.OpsinInverseMatrix = &om
	}
	if o.IntrinsicWidth == 0 && o.IntrinsicHeight == 0 && info.IntrinsicWidth > 0 && info.IntrinsicHeight > 0 && (info.IntrinsicWidth != info.Width || info.IntrinsicHeight != info.Height) {
		o.IntrinsicWidth = info.IntrinsicWidth
		o.IntrinsicHeight = info.IntrinsicHeight
	}
	if o.Format != FormatCodestream {
		if len(o.Exif) == 0 && len(o.Exifs) == 0 {
			if len(info.Exifs) > 1 {
				o.Exifs = info.Exifs
				o.ExifTIFFOffsets = info.ExifTIFFOffsets
			} else if len(info.Exif) > 0 {
				o.Exif = info.Exif
				o.ExifTIFFOffset = info.ExifTIFFOffset
			}
		}
		if len(o.XML) == 0 && len(info.XML) > 0 {
			o.XML = info.XML
		}
		if len(o.JUMBF) == 0 && len(info.JUMBF) > 0 {
			o.JUMBF = info.JUMBF
		}
		if o.GainMap == nil && info.GainMap != nil {
			o.GainMap = info.GainMap
		}
		if o.Level == 0 && info.Level == 10 {
			o.Level = 10
		}
	}
	return o
}

// mergeFrameEncodeOptions 将单帧可选编码覆盖配置合并到动画基础编码选项中
// 入参: base 动画基础编码选项, override 单帧覆盖编码选项（可为nil）
// 返回: EncodeOptions 合并后的该帧生效编码选项
func mergeFrameEncodeOptions(base EncodeOptions, override *EncodeOptions) EncodeOptions {
	if override == nil {
		return base
	}
	res := base
	if override.Distance > 0 {
		res.Distance = override.Distance
		res.Quality = 0
		res.Lossless = false
	} else if override.Quality > 0 {
		res.Quality = override.Quality
		res.Distance = 0
		res.Lossless = override.Quality >= 100
	}
	if override.Lossless {
		res.Lossless = true
		res.Modular = true
		res.Distance = 0
	}
	if override.Modular {
		res.Modular = true
	}
	if override.ModularXYB {
		res.ModularXYB = true
	}
	if override.ChromaSubsampling != ChromaSubsamplingNone {
		res.ChromaSubsampling = override.ChromaSubsampling
	}
	if override.AlphaDistance > 0 {
		res.AlphaDistance = override.AlphaDistance
	}
	if len(override.ECDistance) > 0 {
		res.ECDistance = override.ECDistance
	}
	if override.Effort > 0 {
		res.Effort = override.Effort
	}
	if override.DecodingSpeed > 0 {
		res.DecodingSpeed = override.DecodingSpeed
	}
	if override.Progressive {
		res.Progressive = true
	}
	if override.ProgressiveAC {
		res.ProgressiveAC = true
	}
	if override.QProgressiveAC {
		res.QProgressiveAC = true
	}
	if override.ProgressiveDC > 0 {
		res.ProgressiveDC = override.ProgressiveDC
	}
	if override.UseLFFrame {
		res.UseLFFrame = true
	}
	if override.Workers > 0 {
		res.Workers = override.Workers
	}
	if override.GroupSize > 0 {
		res.GroupSize = override.GroupSize
	}
	if override.Upsampling > 0 {
		res.Upsampling = override.Upsampling
	}
	if len(override.ECUpsampling) > 0 {
		res.ECUpsampling = override.ECUpsampling
	}
	if override.AlreadyDownsampled {
		res.AlreadyDownsampled = true
	}
	if override.DiscardInvisible {
		res.DiscardInvisible = true
	}
	if override.PremultiplyAlpha {
		res.PremultiplyAlpha = true
	}
	if override.RestorationFilter != nil {
		res.RestorationFilter = override.RestorationFilter
	}
	if override.CenterFirst {
		res.CenterFirst = true
	}
	if override.CenterPoint != nil {
		res.CenterPoint = override.CenterPoint
	}
	if override.PhotonNoiseISO > 0 {
		res.PhotonNoiseISO = override.PhotonNoiseISO
	}
	if override.NoiseLUT != nil {
		res.NoiseLUT = override.NoiseLUT
	}
	if len(override.Splines) > 0 {
		res.Splines = override.Splines
	}
	if len(override.Patches) > 0 {
		res.Patches = override.Patches
	}
	return res
}

// resolveFrameUseModular 在既定码流头XYB约束下判定动画单帧应采用Modular还是VarDCT编码模式
// 入参: r 单帧光栅图像, fo 单帧生效编码选项, hdr 码流头配置, baseModular 动画默认Modular标志
// 返回: bool 该帧是否应采用Modular编码模式
func resolveFrameUseModular(r *Raster, fo EncodeOptions, hdr *codestreamHeader, baseModular bool) bool {
	if !hdr.xybEncoded && (fo.ChromaSubsampling == ChromaSubsamplingNone || r.ColorChannels != 3) {
		return true
	}
	if fo.Lossless || fo.Modular || fo.ModularXYB || (fo.Quality >= 100 && fo.Distance == 0) {
		return true
	}
	if fo.Distance > 0 || (fo.Quality > 0 && fo.Quality < 100) {
		for _, ec := range r.ExtraChannels {
			if ec.Type == ExtraChannelBlack {
				return true
			}
		}
		return false
	}
	return baseModular
}

// prepareRasterForEncode 按编码选项对输入光栅执行强制预乘Alpha与透明像素隐藏色平滑预处理
// 入参: raster 原始输入光栅图像, opts 编码选项
// 返回: *Raster 预处理后的光栅图像（无需修改时直接返回原指针）
func prepareRasterForEncode(raster *Raster, opts EncodeOptions) *Raster {
	ai := raster.AlphaIndex()
	if ai < 0 {
		return raster
	}
	needPremul := opts.PremultiplyAlpha && !raster.ExtraChannels[ai].AlphaAssociated
	isLossless := opts.Lossless || (opts.Distance == 0 && opts.Quality >= 100)
	needDiscard := opts.DiscardInvisible && !isLossless
	if !needPremul && !needDiscard {
		return raster
	}
	if raster.ColorChannels+ai >= len(raster.Planes) {
		raster = ensureFloatPlanes(raster)
		if raster.ColorChannels+ai >= len(raster.Planes) {
			return raster
		}
	}
	cp := raster.Clone()
	cp.IntPlanes = nil
	aPlane := cp.Planes[cp.ColorChannels+ai]
	bi := cp.BlackIndex()
	targetChs := make([]int, 0, cp.ColorChannels+1)
	for c := range cp.ColorChannels {
		targetChs = append(targetChs, c)
	}
	if bi >= 0 && cp.ColorChannels+bi < len(cp.Planes) {
		targetChs = append(targetChs, cp.ColorChannels+bi)
	}
	w, h := cp.Width, cp.Height
	if needPremul {
		for _, c := range targetChs {
			p := cp.Planes[c]
			for i := range p {
				p[i] *= float32(clamp01(float64(aPlane[i])))
			}
		}
		cp.ExtraChannels[ai].AlphaAssociated = true
	}
	if needDiscard {
		for _, c := range targetChs {
			p := cp.Planes[c]
			for y := range h {
				row := y * w
				lastVis := -1
				for x := range w {
					if aPlane[row+x] > 0 {
						if lastVis < 0 {
							v := p[row+x]
							for fx := range x {
								p[row+fx] = v
							}
						}
						lastVis = x
					} else if lastVis >= 0 {
						p[row+x] = p[row+lastVis]
					}
				}
				if lastVis < 0 {
					clear(p[row : row+w])
				}
			}
		}
	}
	return cp
}

// shouldUseModular 根据光栅图像属性与编码选项判断是否应选用Modular编码模式
// 入参: raster 待编码光栅图像, opts 编码选项
// 返回: bool 是否使用Modular模式
func shouldUseModular(raster *Raster, opts EncodeOptions) bool {
	if opts.Lossless || opts.Modular || opts.ModularXYB {
		return true
	}
	if opts.Quality >= 100 && opts.Distance == 0 {
		return true
	}
	ce := raster.ColorEncoding
	if opts.ColorEncoding != nil {
		ce = *opts.ColorEncoding
	}
	if ce.ColorSpace == ColorSpaceUnknown || ce.ColorSpace == ColorSpaceXYB {
		return true
	}
	for _, ec := range raster.ExtraChannels {
		if ec.Type == ExtraChannelBlack {
			return true
		}
	}
	return false
}

// shouldUseXYB 根据图像通道、编码模式与色度子采样配置判断码流头是否启用XYB内部色彩编码
// 入参: raster 待编码光栅图像, opts 编码选项, useModular 是否选用Modular模式
// 返回: bool 是否启用XYB内部色彩编码
func shouldUseXYB(raster *Raster, opts EncodeOptions, useModular bool) bool {
	if opts.ChromaSubsampling != ChromaSubsamplingNone && raster.ColorChannels == 3 {
		return false
	}
	if useModular {
		return opts.ModularXYB && !opts.Lossless && raster.ColorChannels == 3
	}
	return true
}

// chromaSubsamplingToJXL 将公开ChromaSubsampling枚举转换为JXL帧头的jpegUpsampling三通道配置
// 入参: sub 色度子采样枚举
// 返回: [3]uint8 对应Cb、Y、Cr三通道的jpegUpsampling参数
func chromaSubsamplingToJXL(sub ChromaSubsampling) [3]uint8 {
	switch sub {
	case ChromaSubsampling422:
		return [3]uint8{0, 2, 0}
	case ChromaSubsampling440:
		return [3]uint8{0, 3, 0}
	case ChromaSubsampling420:
		return [3]uint8{0, 1, 0}
	default:
		return [3]uint8{0, 0, 0}
	}
}

// level5BitDepthOK 判断指定位深是否满足ISO/IEC 18181-1 Level 5约束（16位以内整型或IEEE Float16）
// 入参: bd 待校验位深配置
// 返回: bool 是否满足Level 5位深要求
func level5BitDepthOK(bd BitDepth) bool {
	if bd.FloatSample {
		return bd.BitsPerSample == 16 && bd.ExpBits == 5
	}
	return bd.BitsPerSample <= 16
}

// frameDurationExceedsLevel5 判断单个非零时长动画帧的实际帧率是否超过Level 5规定的120fps上限
// 入参: duration 帧时长（时钟滴答数）, anim 动画时间基头配置
// 返回: bool 帧率超过120fps时返回true
func frameDurationExceedsLevel5(duration uint32, anim AnimationHeader) bool {
	if duration == 0 || anim.TPSDenominator == 0 || anim.TPSNumerator == 0 {
		return false
	}
	hi, prod := bits.Mul64(uint64(duration), uint64(anim.TPSDenominator))
	if hi != 0 {
		return false
	}
	hi2, limit := bits.Mul64(prod, 120)
	if hi2 != 0 {
		return false
	}
	return limit < uint64(anim.TPSNumerator)
}

// resolveCodestreamLevel 根据ISO/IEC 18181-1 Annex M校验Level 5与Level 10规范限制并推导目标档次
// 入参: hdr 码流头配置, requested 用户请求的档次（0表示自动，5或10表示显式指定）
// 返回: uint8 目标档次（5或10）, error 超出Level 10硬上限或请求档次非法/不满足约束时返回错误
func resolveCodestreamLevel(hdr *codestreamHeader, requested uint8) (uint8, error) {
	if requested != 0 && requested != 5 && requested != 10 {
		return 0, formatErrf("encoder", "unsupported codestream level %d", requested)
	}
	pixels := uint64(hdr.width) * uint64(hdr.height)
	if hdr.width > 1<<30 || hdr.height > 1<<30 || pixels > 1<<40 || len(hdr.extraChannels) > 256 || len(hdr.iccProfile) > 1<<28 {
		return 0, formatErr("encoder", "codestream exceeds Level 10 limits")
	}
	if hdr.havePreview && (hdr.preview.Width > 4096 || hdr.preview.Height > 4096) {
		return 0, formatErr("encoder", "preview dimensions exceed Level 10 limits")
	}
	if hdr.haveIntrSize {
		intrPixels := uint64(hdr.intrWidth) * uint64(hdr.intrHeight)
		if hdr.intrWidth > 1<<30 || hdr.intrHeight > 1<<30 || intrPixels > 1<<40 {
			return 0, formatErr("encoder", "intrinsic dimensions exceed Level 10 limits")
		}
	}
	fitsLevel5 := pixels <= 1<<28 && hdr.width <= 1<<18 && hdr.height <= 1<<18 &&
		hdr.modular16Bit && level5BitDepthOK(hdr.bitDepth) &&
		len(hdr.extraChannels) <= 4 && len(hdr.iccProfile) <= 1<<22
	if fitsLevel5 && hdr.haveIntrSize {
		intrPixels := uint64(hdr.intrWidth) * uint64(hdr.intrHeight)
		if hdr.intrWidth > 1<<18 || hdr.intrHeight > 1<<18 || intrPixels > 1<<28 {
			fitsLevel5 = false
		}
	}
	if fitsLevel5 && hdr.havePreview && (hdr.preview.Width > 1024 || hdr.preview.Height > 1024) {
		fitsLevel5 = false
	}
	if fitsLevel5 {
		for _, ec := range hdr.extraChannels {
			if ec.Type == ExtraChannelBlack || ec.DimShift > 3 || !level5BitDepthOK(ec.BitDepth) {
				fitsLevel5 = false
				break
			}
		}
	}
	if requested == 5 && !fitsLevel5 {
		return 0, formatErr("encoder", "codestream exceeds Level 5 limits")
	}
	if requested != 0 {
		return requested, nil
	}
	if fitsLevel5 {
		return 5, nil
	}
	return 10, nil
}

// writeEncodedOutput 按选项决定输出JXL裸码流或ISOBMFF容器并写入目标写入器
// 入参: w 输出写入器, cs 编码后的JXL裸码流, hdr 码流头配置, frameIdx 动画帧索引表, o 编码选项, exceedsLevel5 帧级选项是否超出Level 5档次上限
// 返回: error 封装或写入错误
func writeEncodedOutput(w io.Writer, cs []byte, hdr *codestreamHeader, frameIdx *FrameIndex, o EncodeOptions, exceedsLevel5 bool) error {
	out := cs
	level, err := resolveCodestreamLevel(hdr, o.Level)
	if err != nil {
		return err
	}
	if exceedsLevel5 {
		if o.Level == 5 {
			return formatErr("encoder", "codestream frame options exceed Level 5 limits")
		}
		if o.Level == 0 && level == 5 {
			level = 10
		}
	}
	needContainer := o.Format == FormatContainer ||
		len(o.Exif) > 0 ||
		len(o.Exifs) > 0 ||
		len(o.XML) > 0 ||
		len(o.JUMBF) > 0 ||
		frameIdx != nil ||
		o.GainMap != nil ||
		len(o.ExtraBoxes) > 0 ||
		o.PartialCodestreamSize > 0 ||
		(level != 5 && o.Format != FormatCodestream)
	if needContainer {
		out, err = buildContainer(cs, level, o.Exif, o.ExifTIFFOffset, o.ExifTIFFOffsets, o.Exifs, o.XML, o.JUMBF, frameIdx, o.GainMap, nil, o.ExtraBoxes, o.CompressMeta, o.BrotliEffort, o.PartialCodestreamSize, 0)
		if err != nil {
			return err
		}
	}
	if o.MaxOutputBytes > 0 && uint64(len(out)) > o.MaxOutputBytes {
		return limitErr("output", o.MaxOutputBytes, uint64(len(out)), "encoded output exceeds MaxOutputBytes")
	}
	_, err = w.Write(out)
	return err
}

// writeBlendingInfo 将帧或扩展通道的混合信息按JXL码流语法写入位写入器
// 入参: bw 目标位写入器, bi 混合配置信息, numExtra 扩展通道数量, fullFrame 是否覆盖完整画布
// 返回: error 编码写入错误
func writeBlendingInfo(bw *bitWriter, bi BlendingInfo, numExtra int, fullFrame bool) error {
	if bi.Mode > BlendMul {
		return formatErrf("frame", "invalid blend mode %d", bi.Mode)
	}
	if err := bw.writeU32(uint32(bi.Mode), 0, 0, 1, 0, 2, 0, 3, 2); err != nil {
		return err
	}
	extra := numExtra > 0
	if extra && (bi.Mode == BlendBlend || bi.Mode == BlendMulAdd) {
		if int(bi.AlphaChannel) >= numExtra {
			return formatErr("frame", "blend alpha channel out of range")
		}
		if err := bw.writeU32(bi.AlphaChannel, 0, 0, 1, 0, 2, 0, 3, 3); err != nil {
			return err
		}
	}
	if (extra && (bi.Mode == BlendBlend || bi.Mode == BlendMulAdd)) || bi.Mode == BlendMul {
		bw.writeBool(bi.Clamp)
	}
	if !fullFrame || bi.Mode != BlendReplace {
		bw.writeBits(uint64(bi.Source), 2)
	}
	return nil
}

// resolveGroupSizeShift 根据编码选项解析帧分组尺寸位移值
// 入参: opts 编码选项
// 返回: uint8 分组尺寸位移值
func resolveGroupSizeShift(opts EncodeOptions) uint8 {
	switch opts.GroupSize {
	case 128:
		return 0
	case 256:
		return 1
	case 512:
		return 2
	case 1024:
		return 3
	default:
		return 1
	}
}

// resolveUpsampling 将上采样倍率规范化为JXL支持的1、2、4或8倍
// 入参: u 原始上采样倍率
// 返回: uint32 规范化后的上采样倍率
func resolveUpsampling(u uint32) uint32 {
	switch u {
	case 2, 4, 8:
		return u
	default:
		return 1
	}
}

// buildCodestreamHeaderFromRaster 根据光栅图像与编码选项构建JXL码流头
// 入参: raster 源光栅图像, opts 编码选项, xyb 是否采用XYB内部色彩编码
// 返回: *codestreamHeader 构建好的码流头
func buildCodestreamHeaderFromRaster(raster *Raster, opts EncodeOptions, xyb bool) *codestreamHeader {
	bd := raster.BitDepth
	if opts.BitDepth.BitsPerSample > 0 {
		bd = opts.BitDepth
	}
	if bd.BitsPerSample == 0 {
		bd.BitsPerSample = 8
	}
	ce := raster.ColorEncoding
	if opts.ColorEncoding != nil {
		ce = *opts.ColorEncoding
	}
	if raster.ColorChannels == 1 {
		ce.ColorSpace = ColorSpaceGray
	}
	var icc []byte
	if len(opts.ICCProfile) > 0 {
		icc = opts.ICCProfile
	} else if opts.ColorEncoding == nil || opts.ColorEncoding.WantICC {
		icc = raster.ICCProfile
	}
	if len(icc) > 0 {
		ce.WantICC = true
	}
	tm := ToneMapping{}
	if opts.ToneMapping != nil {
		tm = *opts.ToneMapping
	} else if raster.ToneMapping != (ToneMapping{}) {
		tm = raster.ToneMapping
	}
	if tm.IntensityTarget == 0 {
		if !ce.WantICC && !ce.HaveGamma && ce.TransferFunction == TransferPQ {
			tm.IntensityTarget = 10000.0
		} else if !ce.WantICC && !ce.HaveGamma && ce.TransferFunction == TransferHLG {
			tm.IntensityTarget = 1000.0
		} else {
			tm.IntensityTarget = 255.0
		}
	}
	if tm.IntensityTarget != 255.0 || tm.MinNits != 0 || tm.RelativeToMax || tm.LinearBelow != 0 {
		if validateF16(tm.IntensityTarget) == nil {
			tm.IntensityTarget = f16ToF32(f32ToF16(tm.IntensityTarget))
		}
		if validateF16(tm.MinNits) == nil {
			tm.MinNits = f16ToF32(f32ToF16(tm.MinNits))
		}
		if validateF16(tm.LinearBelow) == nil {
			tm.LinearBelow = f16ToF32(f32ToF16(tm.LinearBelow))
		}
	}
	ori := opts.Orientation
	if ori == 0 {
		ori = OrientationIdentity
	}
	om := defaultOpsinInverseMatrix
	if opts.OpsinInverseMatrix != nil {
		om = *opts.OpsinInverseMatrix
	} else if raster.OpsinInverseMatrix != (OpsinInverseMatrix{}) {
		om = raster.OpsinInverseMatrix
	}
	if xyb && om != defaultOpsinInverseMatrix {
		omValid := validateF16(om.QuantBiasNumerator) == nil
		for i := range 9 {
			if validateF16(om.Matrix[i]) != nil {
				omValid = false
				break
			}
		}
		if omValid {
			for i := range 3 {
				if validateF16(om.OpsinBias[i]) != nil || validateF16(om.QuantBias[i]) != nil {
					omValid = false
					break
				}
			}
		}
		if omValid {
			om = roundtripOpsinMatrixF16(om)
		}
	}
	mod16 := true
	if !xyb {
		maxMainMod16 := uint32(15)
		if raster.ColorChannels == 3 {
			maxMainMod16 = 14
		}
		if bd.FloatSample || bd.BitsPerSample > maxMainMod16 {
			mod16 = false
		}
	}
	if xyb && opts.ModularXYB && (isHDRTransfer(ce) || bd.FloatSample) {
		mod16 = false
	}
	for _, ec := range raster.ExtraChannels {
		if ec.BitDepth.FloatSample || ec.BitDepth.BitsPerSample > 15 {
			mod16 = false
		}
	}
	up2 := defaultUp2Weights
	up4 := defaultUp4Weights
	up8 := defaultUp8Weights
	var hasCustomUp2, hasCustomUp4, hasCustomUp8 bool
	if opts.UpsamplingMode == UpsamplingNearest {
		up2 = nearestUp2Weights
		up4 = nearestUp4Weights
		up8 = nearestUp8Weights
		hasCustomUp2, hasCustomUp4, hasCustomUp8 = true, true, true
	}
	if opts.UpsamplingWeights != nil {
		allZero := opts.UpsamplingWeights.Up2 == ([15]float32{}) &&
			opts.UpsamplingWeights.Up4 == ([55]float32{}) &&
			opts.UpsamplingWeights.Up8 == ([210]float32{})
		if allZero {
			up2 = [15]float32{}
			up4 = [55]float32{}
			up8 = [210]float32{}
			hasCustomUp2, hasCustomUp4, hasCustomUp8 = true, true, true
		} else {
			if opts.UpsamplingWeights.Up2 != ([15]float32{}) {
				up2 = opts.UpsamplingWeights.Up2
				hasCustomUp2 = up2 != defaultUp2Weights
			}
			if opts.UpsamplingWeights.Up4 != ([55]float32{}) {
				up4 = opts.UpsamplingWeights.Up4
				hasCustomUp4 = up4 != defaultUp4Weights
			}
			if opts.UpsamplingWeights.Up8 != ([210]float32{}) {
				up8 = opts.UpsamplingWeights.Up8
				hasCustomUp8 = up8 != defaultUp8Weights
			}
		}
	}
	up := resolveUpsampling(opts.Upsampling)
	hdrW, hdrH := uint32(raster.Width), uint32(raster.Height)
	if opts.AlreadyDownsampled && up > 1 {
		hdrW *= up
		hdrH *= up
	}
	hdr := &codestreamHeader{
		width:         hdrW,
		height:        hdrH,
		orientation:   ori,
		bitDepth:      bd,
		modular16Bit:  mod16,
		extraChannels: append([]ExtraChannelInfo(nil), raster.ExtraChannels...),
		xybEncoded:    xyb,
		colorEncoding: ce,
		toneMapping:   tm,
		opsinMatrix:   om,
		up2Weights:    up2,
		up4Weights:    up4,
		up8Weights:    up8,
		hasCustomUp2:  hasCustomUp2,
		hasCustomUp4:  hasCustomUp4,
		hasCustomUp8:  hasCustomUp8,
		iccProfile:    icc,
	}
	if opts.IntrinsicWidth > 0 && opts.IntrinsicHeight > 0 {
		hdr.haveIntrSize = true
		hdr.intrWidth = uint32(opts.IntrinsicWidth)
		hdr.intrHeight = uint32(opts.IntrinsicHeight)
	}
	if opts.Preview != nil && opts.Preview.Width > 0 && opts.Preview.Height > 0 {
		hdr.havePreview = true
		hdr.preview = PreviewHeader{
			Width:  uint32(opts.Preview.Width),
			Height: uint32(opts.Preview.Height),
		}
	}
	return hdr
}

// buildFrameHeaderForRaster 根据光栅图像、码流头与编码参数构建JXL帧头
// 入参: raster 当前帧光栅图像, hdr 码流头, opts 编码选项, useModular 是否采用Modular模式, isLast 是否为最后一帧, duration 帧持续时间, timecode 帧时间码, name 帧名称, blend 混合信息, haveCrop 是否启用裁剪偏移, x0 水平偏移坐标, y0 垂直偏移坐标, saveRef 保存为参考帧槽位索引
// 返回: *frameHeader 构建好的帧头
func buildFrameHeaderForRaster(
	raster *Raster,
	hdr *codestreamHeader,
	opts EncodeOptions,
	useModular bool,
	isLast bool,
	duration, timecode uint32,
	name string,
	blend BlendingInfo,
	haveCrop bool,
	x0, y0 int32,
	saveRef uint8,
) *frameHeader {
	up := resolveUpsampling(opts.Upsampling)
	numExtra := len(hdr.extraChannels)
	ecUp := make([]uint32, numExtra)
	ecBlend := make([]BlendingInfo, numExtra)
	for i := range numExtra {
		eu := up
		if i < len(opts.ECUpsampling) && opts.ECUpsampling[i] > 0 {
			eu = resolveUpsampling(opts.ECUpsampling[i])
		}
		for (uint64(eu)<<hdr.extraChannels[i].DimShift) < uint64(up) && eu < 8 {
			eu <<= 1
		}
		for (uint64(eu)<<hdr.extraChannels[i].DimShift) > 8 && eu > 1 {
			eu >>= 1
		}
		ecUp[i] = eu
		ecBlend[i] = blend
	}
	gsShift := uint8(1)
	if useModular {
		gsShift = resolveGroupSizeShift(opts)
	}
	frameW, frameH := uint32(raster.Width), uint32(raster.Height)
	if opts.AlreadyDownsampled && up > 1 {
		frameW *= up
		frameH *= up
	}
	doYCbCr := !hdr.xybEncoded && opts.ChromaSubsampling != ChromaSubsamplingNone && raster.ColorChannels == 3
	var jpegUp [3]uint8
	if doYCbCr {
		jpegUp = chromaSubsamplingToJXL(opts.ChromaSubsampling)
	}
	fh := &frameHeader{
		frameType:       FrameRegular,
		encoding:        EncodingVarDCT,
		doYCbCr:         doYCbCr,
		jpegUpsampling:  jpegUp,
		upsampling:      up,
		ecUpsampling:    ecUp,
		groupSizeShift:  gsShift,
		xQMScale:        3,
		bQMScale:        2,
		passes:          PassesInfo{NumPasses: 1},
		haveCrop:        haveCrop,
		x0:              x0,
		y0:              y0,
		width:           frameW,
		height:          frameH,
		blendingInfo:    blend,
		ecBlendingInfo:  ecBlend,
		duration:        duration,
		timecode:        timecode,
		isLast:          isLast,
		saveAsReference: saveRef,
		canReference:    !isLast && (saveRef != 0 || duration == 0),
		name:            name,
		restoration:     defaultRestorationFilter(),
	}
	if useModular {
		fh.encoding = EncodingModular
		fh.xQMScale = 2
		fh.restoration.Gaborish = false
		fh.restoration.EPFIters = 0
		if opts.RestorationFilter != nil {
			fh.restoration = *opts.RestorationFilter
		}
		codedW, codedH := fh.codedSize()
		gd := fh.groupDim()
		if opts.Progressive && !hasWideOrFloatBitDepth(hdr) && (codedW > gd || codedH > gd) {
			fh.passes = PassesInfo{
				NumPasses:  3,
				NumDS:      2,
				Shift:      []uint8{0, 0, 0},
				Downsample: []uint32{4, 2},
				LastPass:   []uint32{0, 1},
			}
		}
		return fh
	}
	if doYCbCr {
		fh.flags |= FlagSkipAdaptiveLFSmoothing
	}
	dist := distanceFromOptions(opts)
	if hdr.xybEncoded {
		switch {
		case dist < 0.3:
			fh.xQMScale = 4
			fh.bQMScale = 3
		case dist < 1.5:
			fh.xQMScale = 3
			fh.bQMScale = 2
		default:
			fh.xQMScale = 2
			fh.bQMScale = 2
		}
	}
	ds := max(0, min(4, opts.DecodingSpeed))
	if opts.RestorationFilter != nil {
		fh.restoration = *opts.RestorationFilter
	} else if doYCbCr {
		fh.restoration.Gaborish = false
		fh.restoration.EPFIters = 1
	} else {
		if dist < 0.5 {
			fh.flags |= FlagSkipAdaptiveLFSmoothing
			fh.restoration.Gaborish = false
			fh.restoration.EPFIters = 0
		} else if dist < 0.8 {
			fh.restoration.Gaborish = true
			fh.restoration.EPFIters = 1
		} else if dist < 3.5 {
			fh.restoration.Gaborish = true
			fh.restoration.EPFIters = 2
		} else {
			fh.restoration.Gaborish = true
			fh.restoration.EPFIters = 3
		}
		if ds >= 2 && fh.restoration.EPFIters > 1 {
			fh.restoration.EPFIters = 1
		}
		if ds >= 3 {
			fh.restoration.Gaborish = false
		}
		if ds >= 4 {
			fh.restoration.EPFIters = 0
			fh.flags |= FlagSkipAdaptiveLFSmoothing
		}
	}
	if opts.QProgressiveAC {
		fh.passes = PassesInfo{
			NumPasses: 3,
			NumDS:     0,
			Shift:     []uint8{2, 1, 0},
		}
	} else if opts.Progressive || opts.ProgressiveAC {
		fh.passes = PassesInfo{
			NumPasses:  3,
			NumDS:      1,
			Shift:      []uint8{0, 1, 0},
			Downsample: []uint32{2},
			LastPass:   []uint32{0},
		}
	}
	return fh
}

// downsampleRasterColor 使用块均值法仅对光栅图像的主色彩平面进行整数倍下采样
// 入参: src 源光栅图像, factor 下采样倍率
// 返回: *Raster 仅含下采样后主色彩平面的光栅图像
func downsampleRasterColor(src *Raster, factor int) *Raster {
	dw := (src.Width + factor - 1) / factor
	dh := (src.Height + factor - 1) / factor
	nColor := min(src.ColorChannels, len(src.Planes))
	planes := make([][]float32, nColor)
	for c := range nColor {
		sp := src.Planes[c]
		dp := make([]float32, dw*dh)
		if len(sp) < src.Width*src.Height {
			planes[c] = dp
			continue
		}
		for y := range dh {
			sy0 := y * factor
			sy1 := min(sy0+factor, src.Height)
			for x := range dw {
				sx0 := x * factor
				sx1 := min(sx0+factor, src.Width)
				var sum float64
				for sy := sy0; sy < sy1; sy++ {
					row := sp[sy*src.Width:]
					for sx := sx0; sx < sx1; sx++ {
						sum += float64(row[sx])
					}
				}
				dp[y*dw+x] = float32(sum / float64((sy1-sy0)*(sx1-sx0)))
			}
		}
		planes[c] = dp
	}
	return &Raster{
		Width:         dw,
		Height:        dh,
		ColorChannels: src.ColorChannels,
		BitDepth:      src.BitDepth,
		ColorEncoding: src.ColorEncoding,
		ICCProfile:    src.ICCProfile,
		Planes:        planes,
	}
}

// rasterToModularChannels 按主色彩与各扩展通道独立上采样倍率将光栅图像转换为Modular整数通道列表
// 入参: raster 源光栅图像, bd 主色彩通道位深, hdrEC 码流头扩展通道元数据列表, colorUp 主色彩上采样倍率, ecUp 各扩展通道独立上采样倍率列表, alreadyDownsampled 输入主色彩是否已预先下采样, skipColor 为真时跳过主色彩通道仅转换扩展通道
// 返回: []modularChannel 转换后的Modular通道切片
func rasterToModularChannels(raster *Raster, bd BitDepth, hdrEC []ExtraChannelInfo, colorUp uint32, ecUp []uint32, alreadyDownsampled, skipColor bool) []modularChannel {
	w, h := raster.Width, raster.Height
	startC := 0
	if skipColor {
		startC = raster.ColorChannels
	}
	totalCh := raster.ColorChannels + len(raster.ExtraChannels)
	chans := make([]modularChannel, totalCh-startC)
	baseSrcBD := raster.BitDepth
	if baseSrcBD.BitsPerSample == 0 {
		baseSrcBD.BitsPerSample = 8
	}
	colorUpNorm := resolveUpsampling(colorUp)
	colorShift := bits.TrailingZeros32(colorUpNorm)
	for c := startC; c < totalCh; c++ {
		chBD := bd
		srcBD := baseSrcBD
		totalShift := colorShift
		if alreadyDownsampled {
			totalShift = 0
		}
		relShift := 0
		if c >= raster.ColorChannels {
			e := c - raster.ColorChannels
			ec := raster.ExtraChannels[e]
			if e < len(hdrEC) && hdrEC[e].BitDepth.BitsPerSample > 0 {
				chBD = hdrEC[e].BitDepth
			} else if ec.BitDepth.BitsPerSample > 0 {
				chBD = ec.BitDepth
			}
			if ec.BitDepth.BitsPerSample > 0 {
				srcBD = ec.BitDepth
			}
			eu := colorUpNorm
			if e < len(ecUp) && ecUp[e] > 0 {
				eu = resolveUpsampling(ecUp[e])
			}
			ecShift := bits.TrailingZeros32(eu) + int(ec.DimShift)
			relShift = max(0, ecShift-colorShift)
			if alreadyDownsampled {
				totalShift = relShift
			} else {
				totalShift = ecShift
			}
		}
		cw := (w + (1 << totalShift) - 1) >> totalShift
		chh := (h + (1 << totalShift) - 1) >> totalShift
		data := make([]int32, cw*chh)
		if totalShift == 0 {
			if !chBD.FloatSample && !srcBD.FloatSample && c < len(raster.IntPlanes) && len(raster.IntPlanes[c]) == w*h && chBD.BitsPerSample == srcBD.BitsPerSample {
				copy(data, raster.IntPlanes[c])
			} else if c < len(raster.Planes) && len(raster.Planes[c]) == w*h {
				for i, v := range raster.Planes[c] {
					data[i] = floatToModularInt(v, chBD)
				}
			}
		} else {
			step := 1 << totalShift
			hasFloat := c < len(raster.Planes) && len(raster.Planes[c]) == w*h
			hasInt := c < len(raster.IntPlanes) && len(raster.IntPlanes[c]) == w*h
			if hasFloat || hasInt {
				for y := range chh {
					sy0 := y * step
					sy1 := min(sy0+step, h)
					for x := range cw {
						sx0 := x * step
						sx1 := min(sx0+step, w)
						var sum float64
						for sy := sy0; sy < sy1; sy++ {
							for sx := sx0; sx < sx1; sx++ {
								if hasFloat {
									sum += float64(raster.Planes[c][sy*w+sx])
								} else {
									sum += float64(modularIntToFloat(raster.IntPlanes[c][sy*w+sx], srcBD))
								}
							}
						}
						data[y*cw+x] = floatToModularInt(float32(sum/float64((sy1-sy0)*(sx1-sx0))), chBD)
					}
				}
			}
		}
		chans[c-startC] = modularChannel{w: cw, h: chh, hshift: relShift, vshift: relShift, data: data}
	}
	return chans
}

// quantStepFromDistance 根据Butteraugli距离与位深计算Modular整数通道的量化步长
// 入参: dist 目标视觉距离, bd 通道位深
// 返回: int32 计算得到的量化步长
func quantStepFromDistance(dist float64, bd BitDepth) int32 {
	if dist <= 0 || bd.FloatSample || math.IsNaN(dist) || math.IsInf(dist, 0) {
		return 1
	}
	bps := bd.BitsPerSample
	if bps == 0 {
		bps = 8
	}
	if bps >= 31 {
		return 1
	}
	scale := float64((uint64(1)<<bps)-1) / 255.0
	raw := math.Round(dist * 3.0 * scale)
	if raw < 1 {
		return 1
	}
	if raw > float64(math.MaxInt32) {
		return math.MaxInt32
	}
	return int32(raw)
}

// computeExtraQuantSteps 为各扩展通道计算对应的Modular量化步长列表
// 入参: extra 扩展通道信息列表, opts 编码选项
// 返回: []int32 与扩展通道一一对应的量化步长切片
func computeExtraQuantSteps(extra []ExtraChannelInfo, opts EncodeOptions) []int32 {
	if len(extra) == 0 {
		return nil
	}
	steps := make([]int32, len(extra))
	for i, ec := range extra {
		steps[i] = 1
		if ec.BitDepth.FloatSample {
			continue
		}
		var ecDist float32
		if i < len(opts.ECDistance) && opts.ECDistance[i] > 0 {
			ecDist = opts.ECDistance[i]
		} else if ec.Type == ExtraChannelAlpha && opts.AlphaDistance > 0 {
			ecDist = opts.AlphaDistance
		}
		if ecDist > 0 {
			steps[i] = quantStepFromDistance(float64(ecDist), ec.BitDepth)
		}
	}
	return steps
}

// buildModularEncodeConfig 根据光栅图像特征、码流头与编码选项构建Modular编码配置
// 入参: raster 源光栅图像, hdr 码流头, opts 编码选项
// 返回: modularEncodeConfig 构建好的Modular编码配置
func buildModularEncodeConfig(raster *Raster, hdr *codestreamHeader, opts EncodeOptions) modularEncodeConfig {
	effort := opts.Effort
	if effort <= 0 {
		effort = 7
	}
	isFloat := hdr.bitDepth.FloatSample
	hasWideOrFloat := hasWideOrFloatBitDepth(hdr)
	hasWideIntOrF32 := hasWideIntOrFloat32BitDepth(hdr)
	lossy := !opts.Lossless && (opts.Distance > 0 || (opts.Quality > 0 && opts.Quality < 100))
	totalCh := raster.ColorChannels + len(raster.ExtraChannels)
	qSteps := make([]int32, totalCh)
	for i := range totalCh {
		qSteps[i] = 1
	}
	if lossy && !isFloat {
		mainStep := quantStepFromDistance(distanceFromOptions(opts), hdr.bitDepth)
		for c := range raster.ColorChannels {
			qSteps[c] = mainStep
		}
	}
	extraQ := computeExtraQuantSteps(hdr.extraChannels, opts)
	for i, q := range extraQ {
		qSteps[raster.ColorChannels+i] = q
	}
	ds := max(0, min(4, opts.DecodingSpeed))
	useSqueeze := (opts.Progressive || (ds < 4 && lossy && effort >= 5 && (raster.Width > 8 || raster.Height > 8))) && !hasWideOrFloat
	maDepth := 3
	maGain := 180.0
	if effort >= 9 {
		maDepth = 5
		maGain = 60.0
	} else if effort >= 8 {
		maDepth = 4
		maGain = 100.0
	}
	pred := uint8(5)
	if effort <= 2 {
		pred = 1
	}
	cfg := modularEncodeConfig{
		useRCT:          raster.ColorChannels == 3 && !hasWideOrFloat,
		autoRCT:         !hasWideOrFloat && effort >= 7 && ds < 3,
		usePalette:      !lossy && !hasWideOrFloat && !opts.Progressive && effort >= 4,
		useDeltaPalette: !lossy && !hasWideOrFloat && !opts.Progressive && effort >= 8 && ds < 2,
		useSqueeze:      useSqueeze,
		useWP:           !hasWideIntOrF32 && !useSqueeze && effort >= 6 && ds < 2,
		useMultiLeafMA:  !hasWideIntOrF32 && effort >= 5 && ds < 2,
		useCrossChannel: !hasWideIntOrF32 && !lossy && !useSqueeze && effort >= 8 && ds < 2,
		useLZ77:         effort >= 6 && ds < 3,
		maMaxDepth:      maDepth,
		maSplitGain:     maGain,
		predictor:       pred,
		quantSteps:      qSteps,
		useANS:          effort >= 3,
		workers:         opts.Workers,
	}
	if hasWideIntOrF32 {
		cfg.predictor = 0
	}
	return cfg
}

// encodeModularFrameSections 将Modular帧通道按单组或多组结构切分并编码为各TOC段数据
// 入参: ctx 取消与超时控制Context, channels 待编码Modular通道列表, cfg Modular编码配置, fh 帧头, hdr 码流头, feat 帧附加特征编码数据, workers 并发工作Goroutine数量
// 返回: [][]byte 编码后的各段字节切片列表, error 编码错误
func encodeModularFrameSections(
	ctx context.Context,
	channels []modularChannel,
	cfg modularEncodeConfig,
	fh *frameHeader,
	hdr *codestreamHeader,
	feat *frameFeaturesEncode,
	workers int,
) ([][]byte, error) {
	if workers > 0 {
		cfg.workers = workers
	}
	w, h := fh.codedSize()
	gd := fh.groupDim()
	gxCount := (w + gd - 1) / gd
	gyCount := (h + gd - 1) / gd
	numGroups := gxCount * gyCount
	lfgd := gd * 8
	lfx := (w + lfgd - 1) / lfgd
	lfy := (h + lfgd - 1) / lfgd
	numLFGroups := lfx * lfy
	np := max(1, int(fh.passes.NumPasses))
	writeModLFDequant := func(targetBW *bitWriter) error {
		if cfg.lfDequant != nil {
			return writeLFChannelDequant(targetBW, *cfg.lfDequant, false)
		}
		if hdr.xybEncoded && fh.encoding == EncodingModular && fh.frameType != FrameLF {
			return writeLFChannelDequant(targetBW, [3]float32{1.0 / 4096.0, 1.0 / 512.0, 1.0 / 512.0}, false)
		}
		targetBW.writeBool(true)
		return nil
	}
	if numGroups == 1 && np == 1 {
		bw := newBitWriter(w * h)
		if err := writeFrameGlobalFeatures(bw, fh, hdr, feat, 0.0, 1.0); err != nil {
			return nil, err
		}
		if err := writeModLFDequant(bw); err != nil {
			return nil, err
		}
		bw.writeBool(false)
		if err := encodeModularSubstreamEx(bw, channels, cfg); err != nil {
			return nil, err
		}
		return [][]byte{bw.bytes()}, nil
	}
	numSections := 2 + numLFGroups + numGroups*np
	sections := make([][]byte, numSections)
	if cfg.useSqueeze && (w > h*gd/2 || h > w*gd/2) {
		cfg.useSqueeze = false
	}
	gmi, globalTransforms, rootCount, usedPalette, globalSqueeze := prepareModularForwardTransforms(channels, cfg)
	globalCount := 0
	for i := range gmi.channels {
		ch := gmi.channels[i]
		if i >= gmi.nbMetaChannels && ch.w > 0 && ch.h > 0 && (ch.w > gd || ch.h > gd) {
			break
		}
		globalCount++
	}
	remChans := gmi.channels[globalCount:]
	type groupSubTask struct {
		secIdx    int
		streamIdx int
		chans     []modularChannel
		quant     []int32
	}
	var tasks []groupSubTask
	for lfg := range numLFGroups {
		gx := lfg % lfx
		gy := lfg / lfx
		x0 := gx * lfgd
		y0 := gy * lfgd
		gw := min(lfgd, w-x0)
		gh := min(lfgd, h-y0)
		var sub []modularChannel
		var subQ []int32
		for _, ch := range remChans {
			if ch.hshift < 3 || ch.vshift < 3 || ch.hshift > 30 || ch.vshift > 30 {
				continue
			}
			if (lfgd>>ch.hshift) <= 0 || (lfgd>>ch.vshift) <= 0 {
				continue
			}
			cx := x0 >> ch.hshift
			cy := y0 >> ch.vshift
			cw := min((gw+(1<<ch.hshift)-1)>>ch.hshift, ch.w-cx)
			chh := min((gh+(1<<ch.vshift)-1)>>ch.vshift, ch.h-cy)
			if cw <= 0 || chh <= 0 {
				continue
			}
			d := make([]int32, cw*chh)
			for ry := range chh {
				copy(d[ry*cw:(ry+1)*cw], ch.data[(cy+ry)*ch.w+cx:(cy+ry)*ch.w+cx+cw])
			}
			qs := max(int32(1), ch.quantStep)
			sub = append(sub, modularChannel{w: cw, h: chh, hshift: ch.hshift, vshift: ch.vshift, quantStep: qs, data: d})
			subQ = append(subQ, qs)
		}
		if len(sub) > 0 {
			tasks = append(tasks, groupSubTask{
				secIdx:    1 + lfg,
				streamIdx: 1 + numLFGroups + lfg,
				chans:     sub,
				quant:     subQ,
			})
		}
	}
	for p := range np {
		minShift, maxShift := passShiftRange(fh.passes, p)
		if minShift >= maxShift {
			continue
		}
		passBase := 2 + numLFGroups + p*numGroups
		for g := range numGroups {
			gx := g % gxCount
			gy := g / gxCount
			x0 := gx * gd
			y0 := gy * gd
			gw := min(gd, w-x0)
			gh := min(gd, h-y0)
			var sub []modularChannel
			var subQ []int32
			for _, ch := range remChans {
				if ch.hshift > 30 || ch.vshift > 30 || (ch.hshift >= 3 && ch.vshift >= 3) {
					continue
				}
				ms := min(ch.hshift, ch.vshift)
				if ms < minShift || ms >= maxShift {
					continue
				}
				if (gd>>ch.hshift) <= 0 || (gd>>ch.vshift) <= 0 {
					continue
				}
				cx := x0 >> ch.hshift
				cy := y0 >> ch.vshift
				cw := min((gw+(1<<ch.hshift)-1)>>ch.hshift, ch.w-cx)
				chh := min((gh+(1<<ch.vshift)-1)>>ch.vshift, ch.h-cy)
				if cw <= 0 || chh <= 0 {
					continue
				}
				d := make([]int32, cw*chh)
				for ry := range chh {
					copy(d[ry*cw:(ry+1)*cw], ch.data[(cy+ry)*ch.w+cx:(cy+ry)*ch.w+cx+cw])
				}
				qs := max(int32(1), ch.quantStep)
				sub = append(sub, modularChannel{w: cw, h: chh, hshift: ch.hshift, vshift: ch.vshift, quantStep: qs, data: d})
				subQ = append(subQ, qs)
			}
			if len(sub) > 0 {
				tasks = append(tasks, groupSubTask{
					secIdx:    passBase + g,
					streamIdx: 1 + 3*numLFGroups + 17 + numGroups*p + g,
					chans:     sub,
					quant:     subQ,
				})
			}
		}
	}
	type taskStage struct {
		minStream int
		maxStream int
		repIdx    int
	}
	var stages []taskStage
	canShareGlobal := len(tasks) > 1
	if canShareGlobal {
		sameShape := func(a, b groupSubTask) bool {
			if len(a.chans) != len(b.chans) || len(a.quant) != len(b.quant) {
				return false
			}
			for i := range a.quant {
				if a.quant[i] != b.quant[i] {
					return false
				}
			}
			return true
		}
		for i, tk := range tasks {
			if len(stages) > 0 && sameShape(tasks[stages[len(stages)-1].repIdx], tk) {
				st := &stages[len(stages)-1]
				if tk.streamIdx > st.maxStream {
					st.maxStream = tk.streamIdx
				}
				repArea := 0
				for _, ch := range tasks[st.repIdx].chans {
					repArea += ch.w * ch.h
				}
				curArea := 0
				for _, ch := range tk.chans {
					curArea += ch.w * ch.h
				}
				if curArea > repArea {
					st.repIdx = i
				}
			} else {
				if len(stages) > 0 && tk.streamIdx <= stages[len(stages)-1].maxStream {
					canShareGlobal = false
					break
				}
				stages = append(stages, taskStage{minStream: tk.streamIdx, maxStream: tk.streamIdx, repIdx: i})
				if len(stages) > 8 {
					canShareGlobal = false
					break
				}
			}
		}
	}
	if canShareGlobal && len(stages) > 0 {
		stageTrees := make([]*maTreeBuildNode, len(stages))
		for si, st := range stages {
			rep := tasks[st.repIdx]
			repPreds := make([]uint8, len(rep.chans))
			for i := range repPreds {
				if globalSqueeze {
					repPreds[i] = 0
				} else if usedPalette {
					repPreds[i] = 1
				} else if cfg.useWP {
					repPreds[i] = 6
				} else {
					repPreds[i] = cfg.predictor
				}
			}
			repMI := &modularImage{channels: rep.chans, wp: gmi.wp}
			stageTrees[si] = buildChannelSubtreeMerged(repMI, len(rep.chans), repPreds, rep.quant, cfg.useWP && !globalSqueeze && !usedPalette, cfg.useMultiLeafMA && !usedPalette, cfg)
		}
		var mergeStages func(lo, hi int) *maTreeBuildNode
		mergeStages = func(lo, hi int) *maTreeBuildNode {
			if lo == hi {
				return stageTrees[lo]
			}
			mid := (lo + hi) / 2
			return &maTreeBuildNode{
				prop:  1,
				val:   int32(stages[mid].maxStream),
				left:  mergeStages(mid+1, hi),
				right: mergeStages(lo, mid),
			}
		}
		nonGlobalRoot := mergeStages(0, len(stages)-1)
		var treeRoot *maTreeBuildNode
		activeGlobal := 0
		for i := range globalCount {
			if gmi.channels[i].w > 0 && gmi.channels[i].h > 0 {
				activeGlobal++
			}
		}
		if activeGlobal > 0 {
			gPreds := make([]uint8, globalCount)
			gQuant := make([]int32, globalCount)
			for i := range globalCount {
				if i < gmi.nbMetaChannels {
					gPreds[i] = 1
					gQuant[i] = 1
				} else if globalSqueeze {
					if i < gmi.nbMetaChannels+rootCount {
						gPreds[i] = 5
					} else {
						gPreds[i] = 0
					}
					gQuant[i] = max(int32(1), gmi.channels[i].quantStep)
				} else if usedPalette {
					gPreds[i] = 1
					gQuant[i] = 1
				} else {
					if cfg.useWP {
						gPreds[i] = 6
					} else {
						gPreds[i] = cfg.predictor
					}
					gQuant[i] = max(int32(1), gmi.channels[i].quantStep)
				}
			}
			globalRoot := buildChannelSubtreeMerged(gmi, globalCount, gPreds, gQuant, cfg.useWP && !globalSqueeze && !usedPalette, cfg.useMultiLeafMA && !usedPalette, cfg)
			treeRoot = &maTreeBuildNode{
				prop:  1,
				val:   0,
				left:  nonGlobalRoot,
				right: globalRoot,
			}
		} else {
			treeRoot = nonGlobalRoot
		}
		globalNodes, numLeaves := flattenMATreeBuildNode(treeRoot)
		var globalTokens []entropyToken
		var globalMult uint32
		if activeGlobal > 0 {
			globalTokens, globalMult = collectModularTokensInto(gmi, globalCount, globalNodes, 0, nil, workers)
		}
		taskTokens := make([][]entropyToken, len(tasks))
		taskMults := make([]uint32, len(tasks))
		innerWorkers := workers
		if resolveWorkers(workers, len(tasks)) > 1 {
			innerWorkers = 1
		}
		if err := runWorkers(ctx, workers, len(tasks), func(_ context.Context, ti int) error {
			subMI := &modularImage{channels: tasks[ti].chans, wp: gmi.wp}
			taskTokens[ti], taskMults[ti] = collectModularTokensInto(subMI, len(tasks[ti].chans), globalNodes, tasks[ti].streamIdx, nil, innerWorkers)
			return nil
		}); err != nil {
			return nil, err
		}
		allStreams := make([][]entropyToken, 0, len(tasks)+1)
		allMults := make([]uint32, 0, len(tasks)+1)
		if activeGlobal > 0 {
			allStreams = append(allStreams, globalTokens)
			allMults = append(allMults, globalMult)
		}
		allStreams = append(allStreams, taskTokens...)
		allMults = append(allMults, taskMults...)
		maxTokenVal := uint32(0)
		for _, st := range allStreams {
			for _, tk := range st {
				if tk.val > maxTokenVal {
					maxTokenVal = tk.val
				}
			}
		}
		msbInToken := uint32(1)
		if maxTokenVal >= 1<<30 {
			msbInToken = 2
		}
		baseCfg := hybridUintConfig{splitExponent: 4, split: 16, msbInToken: msbInToken, lsbInToken: 0}
		initCl := make([]uint8, numLeaves)
		for i := range numLeaves {
			initCl[i] = uint8(i % min(numLeaves, 254))
		}
		clusters, numClusters := clusterHistograms(initCl, allStreams, baseCfg, min(numLeaves, 254))
		configs := make([]hybridUintConfig, numClusters)
		for i := range numClusters {
			configs[i] = baseCfg
		}
		lfgBW := newBitWriter(1024)
		if err := writeFrameGlobalFeatures(lfgBW, fh, hdr, feat, 0.0, 1.0); err != nil {
			return nil, err
		}
		if err := writeModLFDequant(lfgBW); err != nil {
			return nil, err
		}
		lfgBW.writeBool(true)
		writeMATree(lfgBW, globalNodes)
		globalEE, lzSyms, err := buildAndWriteEntropyEncoderWithLZ77(lfgBW, numLeaves, clusters, allStreams, allMults, configs, cfg.useANS, cfg.useLZ77)
		if err != nil {
			return nil, err
		}
		defer globalEE.release()
		defer lzSyms.release()
		lfgBW.writeBool(true)
		lfgBW.writeBool(true)
		if err := lfgBW.writeU32(uint32(len(globalTransforms)), 0, 0, 1, 0, 2, 4, 18, 8); err != nil {
			return nil, err
		}
		for _, tr := range globalTransforms {
			if err := writeModularTransform(lfgBW, tr); err != nil {
				return nil, err
			}
		}
		symOff := 0
		if activeGlobal > 0 {
			if lzSyms != nil {
				globalEE.encodeRawSyms(lfgBW, lzSyms.streams[0])
			} else {
				globalEE.encodeStream(lfgBW, globalTokens)
			}
			symOff = 1
		}
		sections[0] = lfgBW.bytes()
		if err := runWorkers(ctx, workers, len(tasks), func(_ context.Context, ti int) error {
			gbw := newBitWriter(len(taskTokens[ti]) + 64)
			gbw.writeBool(true)
			gbw.writeBool(true)
			if err := gbw.writeU32(0, 0, 0, 1, 0, 2, 4, 18, 8); err != nil {
				return err
			}
			if len(taskTokens[ti]) > 0 {
				if lzSyms != nil {
					globalEE.encodeRawSyms(gbw, lzSyms.streams[symOff+ti])
				} else {
					globalEE.encodeStream(gbw, taskTokens[ti])
				}
			}
			sections[tasks[ti].secIdx] = gbw.bytes()
			return nil
		}); err != nil {
			return nil, err
		}
		return sections, nil
	}
	lfgBW := newBitWriter(256)
	if err := writeFrameGlobalFeatures(lfgBW, fh, hdr, feat, 0.0, 1.0); err != nil {
		return nil, err
	}
	if err := writeModLFDequant(lfgBW); err != nil {
		return nil, err
	}
	lfgBW.writeBool(false)
	if err := encodeModularChannelsBody(lfgBW, gmi, globalTransforms, globalCount, rootCount, usedPalette, globalSqueeze, cfg); err != nil {
		return nil, err
	}
	sections[0] = lfgBW.bytes()
	subWorkers := workers
	if resolveWorkers(workers, len(tasks)) > 1 {
		subWorkers = 1
	}
	if err := runWorkers(ctx, workers, len(tasks), func(_ context.Context, ti int) error {
		tk := tasks[ti]
		subCfg := cfg
		subCfg.workers = subWorkers
		subCfg.useRCT = false
		subCfg.usePalette = false
		subCfg.useSqueeze = false
		if globalSqueeze {
			subCfg.useWP = false
			subCfg.predictor = 0
		} else if usedPalette {
			subCfg.useWP = false
			subCfg.predictor = 1
		}
		subCfg.quantSteps = tk.quant
		gbw := newBitWriter(256)
		if err := encodeModularSubstreamEx(gbw, tk.chans, subCfg); err != nil {
			return err
		}
		sections[tk.secIdx] = gbw.bytes()
		return nil
	}); err != nil {
		return nil, err
	}
	return sections, nil
}

// buildModularChannelsAndConfig 按码流头色彩空间（RGB/XYB/YCbCr）与编码选项生成Modular通道列表及编码配置
// 入参: raster 源光栅图像, hdr 码流头, fh 当前帧头, opts 编码选项
// 返回: []modularChannel 待编码Modular通道列表, modularEncodeConfig 匹配的Modular编码配置
func buildModularChannelsAndConfig(raster *Raster, hdr *codestreamHeader, fh *frameHeader, opts EncodeOptions) ([]modularChannel, modularEncodeConfig) {
	mcfg := buildModularEncodeConfig(raster, hdr, opts)
	if hdr.xybEncoded && raster.ColorChannels == 3 {
		colorRaster := raster
		if fh.upsampling > 1 && !opts.AlreadyDownsampled {
			colorRaster = downsampleRasterColor(raster, int(fh.upsampling))
		}
		xP, yP, bP := rasterToXYBPlanes(colorRaster, hdr.colorEncoding, hdr.iccProfile, hdr.opsinMatrix, hdr.toneMapping.IntensityTarget, opts.Workers)
		cw, ch := colorRaster.Width, colorRaster.Height
		n := cw * ch
		yData := make([]int32, n)
		xData := make([]int32, n)
		bData := make([]int32, n)
		for i := range n {
			yv := roundClampInt32(float64(yP[i]) * 512.0)
			xv := roundClampInt32(float64(xP[i]) * 4096.0)
			bvRaw := int64(roundClampInt32(float64(bP[i])*512.0)) - int64(yv)
			yData[i] = yv
			xData[i] = xv
			bData[i] = int32(clamp64(bvRaw, math.MinInt32, math.MaxInt32))
		}
		chans := []modularChannel{
			{w: cw, h: ch, data: yData},
			{w: cw, h: ch, data: xData},
			{w: cw, h: ch, data: bData},
		}
		if len(raster.ExtraChannels) > 0 {
			chans = append(chans, rasterToModularChannels(raster, hdr.bitDepth, hdr.extraChannels, fh.upsampling, fh.ecUpsampling, opts.AlreadyDownsampled, true)...)
		}
		dist := distanceFromOptions(opts)
		if !opts.Lossless && dist > 0 {
			if mcfg.useSqueeze {
				mcfg.quantSteps[0] = max(int32(1), roundClampInt32(dist*2.5))
				mcfg.quantSteps[1] = max(int32(1), roundClampInt32(dist*7.0))
				mcfg.quantSteps[2] = max(int32(1), roundClampInt32(dist*3.5))
			} else {
				mcfg.quantSteps[0] = max(int32(1), roundClampInt32(dist*4.0))
				mcfg.quantSteps[1] = max(int32(1), roundClampInt32(dist*12.0))
				mcfg.quantSteps[2] = max(int32(1), roundClampInt32(dist*6.0))
			}
		}
		mcfg.useRCT = false
		mcfg.autoRCT = false
		mcfg.usePalette = false
		return chans, mcfg
	}
	if fh.doYCbCr && raster.ColorChannels == 3 {
		colorRaster := raster
		if fh.upsampling > 1 && !opts.AlreadyDownsampled {
			colorRaster = downsampleRasterColor(raster, int(fh.upsampling))
		}
		cbP, yP, crP := rgbToYCbCrWorkers(colorRaster.Planes[0], colorRaster.Planes[1], colorRaster.Planes[2], opts.Workers)
		src := [3][]float32{cbP, yP, crP}
		hs, vs, _ := computeVarDCTChannelShifts(fh)
		cw, ch := colorRaster.Width, colorRaster.Height
		maxV := float64((uint64(1) << hdr.bitDepth.BitsPerSample) - 1)
		chans := make([]modularChannel, 3)
		for c := range 3 {
			sh := 1 << hs[c]
			sv := 1 << vs[c]
			sw := (cw + sh - 1) / sh
			shh := (ch + sv - 1) / sv
			data := make([]int32, sw*shh)
			for y := range shh {
				sy0 := y * sv
				sy1 := min(sy0+sv, ch)
				for x := range sw {
					sx0 := x * sh
					sx1 := min(sx0+sh, cw)
					var sum float64
					for sy := sy0; sy < sy1; sy++ {
						for sx := sx0; sx < sx1; sx++ {
							sum += float64(src[c][sy*cw+sx])
						}
					}
					avg := sum / float64((sy1-sy0)*(sx1-sx0))
					if hdr.bitDepth.FloatSample {
						data[y*sw+x] = floatToModularInt(float32(avg), hdr.bitDepth)
					} else {
						data[y*sw+x] = roundClampInt32(avg * maxV)
					}
				}
			}
			chans[c] = modularChannel{w: sw, h: shh, hshift: hs[c], vshift: vs[c], data: data}
		}
		if len(raster.ExtraChannels) > 0 {
			chans = append(chans, rasterToModularChannels(raster, hdr.bitDepth, hdr.extraChannels, fh.upsampling, fh.ecUpsampling, opts.AlreadyDownsampled, true)...)
		}
		mcfg.useRCT = false
		mcfg.autoRCT = false
		mcfg.usePalette = false
		return chans, mcfg
	}
	return rasterToModularChannels(raster, hdr.bitDepth, hdr.extraChannels, fh.upsampling, fh.ecUpsampling, opts.AlreadyDownsampled, false), mcfg
}

// writeFrameWithSections 向位写入器写入帧头、TOC表及字节对齐的各分段载荷
// 入参: bw 目标位写入器, fh 帧头, hdr 码流头, sections 各逻辑段字节数据, centerFirst 是否按中心优先顺序重排分段, centerPoint 可选自定义中心优先焦点像素坐标
// 返回: error 写入错误
func writeFrameWithSections(bw *bitWriter, fh *frameHeader, hdr *codestreamHeader, sections [][]byte, centerFirst bool, centerPoint *image.Point) error {
	if err := writeFrameHeader(bw, fh, hdr); err != nil {
		return err
	}
	numGroups, numLFGroups, _ := fh.groupCounts()
	if centerFirst && numGroups > 1 {
		codedW, codedH := fh.codedSize()
		gd := fh.groupDim()
		gxCount := (codedW + gd - 1) / gd
		gyCount := (codedH + gd - 1) / gd
		np := int(fh.passes.NumPasses)
		if np < 1 {
			np = 1
		}
		centerGX, centerGY := -1, -1
		if centerPoint != nil {
			up := max(1, int(fh.upsampling))
			centerGX = min(gxCount-1, max(0, centerPoint.X/(gd*up)))
			centerGY = min(gyCount-1, max(0, centerPoint.Y/(gd*up)))
		}
		perm, secByStream := buildCenterFirstOrder(numGroups, numLFGroups, np, gxCount, gyCount, centerGX, centerGY)
		if len(perm) == len(sections) {
			sizes := make([]uint32, len(sections))
			for i, logicalIdx := range secByStream {
				sizes[i] = uint32(len(sections[logicalIdx]))
			}
			if err := writeFrameTOCWithPerm(bw, sizes, perm); err != nil {
				return err
			}
			for _, logicalIdx := range secByStream {
				bw.writeBytesAligned(sections[logicalIdx])
			}
			return nil
		}
	}
	sizes := make([]uint32, len(sections))
	for i, s := range sections {
		sizes[i] = uint32(len(s))
	}
	if err := writeFrameTOC(bw, sizes); err != nil {
		return err
	}
	for _, s := range sections {
		bw.writeBytesAligned(s)
	}
	return nil
}

// writePreviewFrame 将预览光栅图像编码为预览帧并写入位写入器
// 入参: ctx 取消与超时控制Context, bw 目标位写入器, preview 预览光栅图像, hdr 主码流头, useModular 是否采用Modular模式, opts 编码选项
// 返回: error 编码或写入错误
func writePreviewFrame(ctx context.Context, bw *bitWriter, preview *Raster, hdr *codestreamHeader, useModular bool, opts EncodeOptions) error {
	if err := validateRasterForEncode(preview); err != nil {
		return err
	}
	if err := checkLimitsPixels(opts.Limits, uint64(preview.Width), uint64(preview.Height)); err != nil {
		return err
	}
	preview = ensureFloatPlanes(preview)
	if preview.ColorChannels != hdr.colorChannels() {
		return formatErr("encoder", "preview channel layout mismatch")
	}
	if !hdr.xybEncoded && !useModular {
		useModular = true
	}
	if len(preview.ExtraChannels) < len(hdr.extraChannels) {
		cp := preview.Clone()
		nPix := cp.Width * cp.Height
		newExtra := make([]ExtraChannelInfo, len(hdr.extraChannels))
		newPlanes := make([][]float32, cp.ColorChannels+len(hdr.extraChannels))
		copy(newPlanes[:cp.ColorChannels], cp.Planes[:cp.ColorChannels])
		var newInt [][]int32
		if len(cp.IntPlanes) >= cp.ColorChannels {
			newInt = make([][]int32, cp.ColorChannels+len(hdr.extraChannels))
			copy(newInt[:cp.ColorChannels], cp.IntPlanes[:cp.ColorChannels])
		}
		used := make([]bool, len(cp.ExtraChannels))
		for e, ec := range hdr.extraChannels {
			newExtra[e] = ec
			matched := -1
			for pe, pec := range cp.ExtraChannels {
				if !used[pe] && pec.Type == ec.Type {
					matched = pe
					used[pe] = true
					break
				}
			}
			if matched >= 0 {
				newPlanes[cp.ColorChannels+e] = cp.Planes[cp.ColorChannels+matched]
				if newInt != nil && cp.ColorChannels+matched < len(cp.IntPlanes) {
					newInt[cp.ColorChannels+e] = cp.IntPlanes[cp.ColorChannels+matched]
				}
				continue
			}
			fp := make([]float32, nPix)
			var defVal float32
			if ec.Type == ExtraChannelAlpha {
				defVal = 1.0
				for i := range nPix {
					fp[i] = 1.0
				}
			}
			newPlanes[cp.ColorChannels+e] = fp
			if newInt != nil {
				ip := make([]int32, nPix)
				if defVal != 0 {
					ecBD := ec.BitDepth
					if ecBD.BitsPerSample == 0 {
						ecBD = hdr.bitDepth
					}
					iv := floatToModularInt(defVal, ecBD)
					for i := range nPix {
						ip[i] = iv
					}
				}
				newInt[cp.ColorChannels+e] = ip
			}
		}
		cp.ExtraChannels = newExtra
		cp.Planes = newPlanes
		cp.IntPlanes = newInt
		preview = cp
	}
	if len(preview.ExtraChannels) != len(hdr.extraChannels) {
		return formatErr("encoder", "preview channel layout mismatch")
	}
	preview = prepareRasterForEncode(preview, opts)
	prevHdr := *hdr
	prevHdr.width = uint32(preview.Width)
	prevHdr.height = uint32(preview.Height)
	prevOpts := opts
	prevOpts.Upsampling = 1
	prevOpts.ECUpsampling = nil
	prevOpts.AlreadyDownsampled = false
	prevOpts.ChromaSubsampling = ChromaSubsamplingNone
	prevOpts.Progressive = false
	prevOpts.ProgressiveAC = false
	prevOpts.QProgressiveAC = false
	prevOpts.ProgressiveDC = 0
	prevOpts.CenterFirst = false
	prevOpts.CenterPoint = nil
	prevOpts.Preview = nil
	prevOpts.Patches = nil
	prevOpts.Splines = nil
	prevOpts.PhotonNoiseISO = 0
	prevOpts.NoiseLUT = nil
	prevOpts.UseLFFrame = false
	pfh := buildFrameHeaderForRaster(preview, &prevHdr, prevOpts, useModular, true, 0, 0, "", BlendingInfo{Mode: BlendReplace}, false, 0, 0, 0)
	var sections [][]byte
	var err error
	if useModular {
		chans, mcfg := buildModularChannelsAndConfig(preview, &prevHdr, pfh, prevOpts)
		sections, err = encodeModularFrameSections(ctx, chans, mcfg, pfh, &prevHdr, nil, opts.Workers)
	} else {
		var vd *vardctFrameData
		sections, vd, err = encodeVarDCTFrameData(ctx, preview, &prevHdr, pfh, prevOpts, nil)
		if vd != nil {
			vd.release()
		}
	}
	if err != nil {
		return err
	}
	return writeFrameWithSections(bw, pfh, &prevHdr, sections, false, nil)
}

// buildFeaturesForMainFrame 根据编码选项构建主帧的补丁图集、样条及噪声等附加特征
// 入参: opts 编码选项, hdr 码流头, fh 待更新标志位的主帧头, patchRef 补丁参考图集使用的参考帧槽位索引
// 返回: *Raster 补丁参考图集光栅图像, *frameFeaturesEncode 主帧附加特征结构, error 构建错误
func buildFeaturesForMainFrame(opts EncodeOptions, hdr *codestreamHeader, fh *frameHeader, patchRef uint8) (*Raster, *frameFeaturesEncode, error) {
	var feat frameFeaturesEncode
	hasFeat := false
	var patchAtlas *Raster
	if len(opts.Patches) > 0 {
		numColor := hdr.colorChannels()
		numExtra := len(hdr.extraChannels)
		maxPatchW := 0
		totalArea := int64(0)
		for _, ps := range opts.Patches {
			if ps.Source == nil || ps.Source.Width <= 0 || ps.Source.Height <= 0 || len(ps.Placements) == 0 {
				return nil, nil, formatErr("patches", "invalid patch specification")
			}
			if ps.Source.ColorChannels != numColor {
				return nil, nil, formatErr("patches", "patch source color channel count mismatch")
			}
			if ps.Source.Width > maxPatchW {
				maxPatchW = ps.Source.Width
			}
			totalArea += int64(ps.Source.Width) * int64(ps.Source.Height)
		}
		targetW := max(maxPatchW, min(2048, int(math.Ceil(math.Sqrt(float64(totalArea)*1.25)))))
		order := make([]int, len(opts.Patches))
		for i := range order {
			order[i] = i
		}
		sort.SliceStable(order, func(i, j int) bool {
			hi, hj := opts.Patches[order[i]].Source.Height, opts.Patches[order[j]].Source.Height
			if hi != hj {
				return hi > hj
			}
			return opts.Patches[order[i]].Source.Width > opts.Patches[order[j]].Source.Width
		})
		type shelfSlot struct{ x, y int }
		slots := make([]shelfSlot, len(opts.Patches))
		pad := 0
		if len(opts.Patches) > 1 {
			pad = 4
		}
		curX, curY, rowH, atlasW := 0, 0, 0, 0
		for _, idx := range order {
			sw, sh := opts.Patches[idx].Source.Width, opts.Patches[idx].Source.Height
			if curX > 0 && curX+sw > targetW {
				curY += rowH + pad
				curX = 0
				rowH = 0
			}
			slots[idx] = shelfSlot{x: curX, y: curY}
			if curX+sw > atlasW {
				atlasW = curX + sw
			}
			curX += sw + pad
			if sh > rowH {
				rowH = sh
			}
		}
		atlasH := curY + rowH
		hasAlpha := false
		alphaCh := uint32(0)
		for i, ec := range hdr.extraChannels {
			if ec.Type == ExtraChannelAlpha {
				hasAlpha = true
				alphaCh = uint32(i)
				break
			}
		}
		if err := checkCanvasMemoryLimit(opts.Limits, uint64(atlasW), uint64(atlasH), uint64(numColor+numExtra), "patch atlas buffer"); err != nil {
			return nil, nil, err
		}
		atlas, err := NewRaster(atlasW, atlasH, numColor, hdr.extraChannels)
		if err != nil {
			return nil, nil, err
		}
		atlas.BitDepth = hdr.bitDepth
		atlas.ColorEncoding = hdr.colorEncoding
		if !hdr.bitDepth.FloatSample {
			allInt := true
			for _, ec := range hdr.extraChannels {
				if ec.BitDepth.FloatSample {
					allInt = false
					break
				}
			}
			if allInt {
				atlas.IntPlanes = make([][]int32, len(atlas.Planes))
				for c := range atlas.IntPlanes {
					atlas.IntPlanes[c] = make([]int32, atlasW*atlasH)
				}
			}
		}
		codedW, codedH := fh.codedSize()
		if fh.upsampling > 1 {
			for e := range numExtra {
				eu := uint32(1)
				if e < len(fh.ecUpsampling) && fh.ecUpsampling[e] > 0 {
					eu = fh.ecUpsampling[e]
				}
				if (uint64(eu) << hdr.extraChannels[e].DimShift) != uint64(fh.upsampling) {
					return nil, nil, formatErr("patches", "upsampled patch frame requires all extra channels to match colour upsampling")
				}
			}
		}
		for i, ps := range opts.Patches {
			src := ps.Source
			xOff, yOff := slots[i].x, slots[i].y
			srcPixels := src.Width * src.Height
			srcExtraIdx := make([]int, numExtra)
			usedSrcEC := make([]bool, len(src.ExtraChannels))
			for e := range numExtra {
				srcExtraIdx[e] = -1
				if e < len(src.ExtraChannels) && src.ExtraChannels[e].Type == hdr.extraChannels[e].Type {
					srcExtraIdx[e] = e
					usedSrcEC[e] = true
				}
			}
			for e := range numExtra {
				if srcExtraIdx[e] >= 0 {
					continue
				}
				for se, sec := range src.ExtraChannels {
					if !usedSrcEC[se] && sec.Type == hdr.extraChannels[e].Type {
						srcExtraIdx[e] = se
						usedSrcEC[se] = true
						break
					}
				}
			}
			for c := range len(atlas.Planes) {
				chBD := hdr.bitDepth
				srcBD := src.BitDepth
				srcC := c
				if c >= numColor {
					ecIdx := c - numColor
					if hdr.extraChannels[ecIdx].BitDepth.BitsPerSample > 0 {
						chBD = hdr.extraChannels[ecIdx].BitDepth
					}
					se := srcExtraIdx[ecIdx]
					if se >= 0 {
						srcC = src.ColorChannels + se
						if src.ExtraChannels[se].BitDepth.BitsPerSample > 0 {
							srcBD = src.ExtraChannels[se].BitDepth
						}
					} else if len(src.ExtraChannels) == 0 {
						srcC = c
					} else {
						srcC = -1
					}
				}
				if srcBD.BitsPerSample == 0 {
					srcBD = chBD
				}
				if srcC >= 0 && srcC < len(src.Planes) && len(src.Planes[srcC]) >= srcPixels {
					for y := range src.Height {
						rowDst := (yOff+y)*atlasW + xOff
						copy(atlas.Planes[c][rowDst:rowDst+src.Width], src.Planes[srcC][y*src.Width:(y+1)*src.Width])
					}
					if atlas.IntPlanes != nil {
						if srcC < len(src.IntPlanes) && len(src.IntPlanes[srcC]) >= srcPixels && !srcBD.FloatSample && srcBD.BitsPerSample == chBD.BitsPerSample {
							for y := range src.Height {
								rowDst := (yOff+y)*atlasW + xOff
								copy(atlas.IntPlanes[c][rowDst:rowDst+src.Width], src.IntPlanes[srcC][y*src.Width:(y+1)*src.Width])
							}
						} else {
							for y := range src.Height {
								rowDst := (yOff+y)*atlasW + xOff
								for x := range src.Width {
									atlas.IntPlanes[c][rowDst+x] = floatToModularInt(src.Planes[srcC][y*src.Width+x], chBD)
								}
							}
						}
					}
				} else if srcC >= 0 && srcC < len(src.IntPlanes) && len(src.IntPlanes[srcC]) >= srcPixels {
					for y := range src.Height {
						rowDst := (yOff+y)*atlasW + xOff
						for x := range src.Width {
							fv := modularIntToFloat(src.IntPlanes[srcC][y*src.Width+x], srcBD)
							atlas.Planes[c][rowDst+x] = fv
							if atlas.IntPlanes != nil {
								atlas.IntPlanes[c][rowDst+x] = floatToModularInt(fv, chBD)
							}
						}
					}
				} else if c >= numColor && hdr.extraChannels[c-numColor].Type == ExtraChannelAlpha {
					maxInt := floatToModularInt(1.0, chBD)
					for y := range src.Height {
						rowDst := (yOff+y)*atlasW + xOff
						for x := range src.Width {
							atlas.Planes[c][rowDst+x] = 1.0
							if atlas.IntPlanes != nil {
								atlas.IntPlanes[c][rowDst+x] = maxInt
							}
						}
					}
				}
			}
			positions := make([]patchPosition, len(ps.Placements))
			for j, pl := range ps.Placements {
				if pl.X < 0 || pl.Y < 0 || int64(pl.X)+int64(src.Width) > int64(codedW) || int64(pl.Y)+int64(src.Height) > int64(codedH) {
					return nil, nil, formatErr("patches", "patch placement out of frame bounds")
				}
				pmode := uint32(1)
				switch pl.Blend {
				case BlendReplace:
					pmode = 1
				case BlendAdd:
					pmode = 2
				case BlendMul:
					pmode = 3
				case BlendBlend:
					if hasAlpha {
						pmode = 4
					} else {
						pmode = 1
					}
				case BlendMulAdd:
					if hasAlpha {
						pmode = 6
					} else {
						pmode = 2
					}
				}
				blends := make([]patchBlend, numExtra+1)
				blends[0] = patchBlend{mode: pmode, alphaChannel: alphaCh, clamp: pl.Clamp}
				for e := range numExtra {
					blends[e+1] = patchBlend{mode: pmode, alphaChannel: alphaCh, clamp: pl.Clamp}
				}
				positions[j] = patchPosition{x: int32(pl.X), y: int32(pl.Y), blending: blends}
			}
			feat.patches = append(feat.patches, patchEntry{
				ref:       uint32(patchRef),
				x0:        uint32(xOff),
				y0:        uint32(yOff),
				width:     uint32(src.Width),
				height:    uint32(src.Height),
				positions: positions,
			})
		}
		patchAtlas = atlas
		fh.flags |= FlagPatches
		hasFeat = true
	}
	if len(opts.Splines) > 0 {
		if !hdr.xybEncoded {
			return nil, nil, formatErr("splines", "splines require XYB encoding")
		}
		feat.splines = opts.Splines
		fh.flags |= FlagSplines
		hasFeat = true
	}
	if opts.NoiseLUT != nil {
		if !hdr.xybEncoded {
			return nil, nil, formatErr("noise", "noise requires XYB encoding")
		}
		np := noiseParams{lut: *opts.NoiseLUT}
		feat.noise = &np
		fh.flags |= FlagNoise
		hasFeat = true
	} else if opts.PhotonNoiseISO > 0 {
		if !hdr.xybEncoded {
			return nil, nil, formatErr("noise", "noise requires XYB encoding")
		}
		np := noiseParams{lut: noiseLUTFromISO(opts.PhotonNoiseISO, int(hdr.width), int(hdr.height))}
		feat.noise = &np
		fh.flags |= FlagNoise
		hasFeat = true
	}
	if !hasFeat {
		return nil, nil, nil
	}
	return patchAtlas, &feat, nil
}

// writePatchRefFrame 将补丁参考图集编码为仅参考帧并写入位写入器
// 入参: ctx 取消与超时控制Context, bw 目标位写入器, atlas 补丁参考图集, hdr 码流头, useModular 是否采用Modular模式, opts 编码选项, refSlot 保存目标参考槽位索引
// 返回: error 编码或写入错误
func writePatchRefFrame(ctx context.Context, bw *bitWriter, atlas *Raster, hdr *codestreamHeader, useModular bool, opts EncodeOptions, refSlot uint8) error {
	if !hdr.xybEncoded && !useModular {
		useModular = true
	}
	refOpts := opts
	refOpts.Upsampling = 1
	refOpts.ECUpsampling = nil
	refOpts.AlreadyDownsampled = false
	if !hdr.xybEncoded && opts.ChromaSubsampling != ChromaSubsamplingNone {
		refOpts.ChromaSubsampling = ChromaSubsampling444
	} else {
		refOpts.ChromaSubsampling = ChromaSubsamplingNone
	}
	refOpts.Progressive = false
	refOpts.ProgressiveAC = false
	refOpts.QProgressiveAC = false
	refOpts.ProgressiveDC = 0
	refOpts.CenterFirst = false
	refOpts.CenterPoint = nil
	refOpts.Patches = nil
	refOpts.Splines = nil
	refOpts.PhotonNoiseISO = 0
	refOpts.NoiseLUT = nil
	refOpts.UseLFFrame = false
	rfh := buildFrameHeaderForRaster(atlas, hdr, refOpts, useModular, false, 0, 0, "", BlendingInfo{Mode: BlendReplace}, true, 0, 0, refSlot)
	rfh.frameType = FrameReferenceOnly
	rfh.saveBeforeCT = true
	var sections [][]byte
	var err error
	if useModular {
		chans, mcfg := buildModularChannelsAndConfig(atlas, hdr, rfh, refOpts)
		sections, err = encodeModularFrameSections(ctx, chans, mcfg, rfh, hdr, nil, opts.Workers)
	} else {
		var vd *vardctFrameData
		sections, vd, err = encodeVarDCTFrameData(ctx, atlas, hdr, rfh, refOpts, nil)
		if vd != nil {
			vd.release()
		}
	}
	if err != nil {
		return err
	}
	return writeFrameWithSections(bw, rfh, hdr, sections, false, nil)
}

// ensureFloatPlanes 确保校验通过的Raster具备完整Planes浮点切片，仅含IntPlanes时浅拷贝物化Planes
// 入参: r 已通过完整性校验的源光栅图像
// 返回: *Raster 保证包含完整Planes的光栅图像指针
func ensureFloatPlanes(r *Raster) *Raster {
	nPix := r.Width * r.Height
	totalCh := r.ColorChannels + len(r.ExtraChannels)
	hasFloat := len(r.Planes) >= totalCh
	if hasFloat {
		for c := range totalCh {
			if len(r.Planes[c]) < nPix {
				hasFloat = false
				break
			}
		}
	}
	if hasFloat {
		return r
	}
	cp := *r
	cp.Planes = r.floatPlanes(nPix)
	return &cp
}

// validateRasterForEncode 校验待编码Raster的尺寸、主色通道数及像素平面完整性以防止越界与溢出
// 入参: r 待校验光栅图像
// 返回: error 光栅结构非法或平面截断时返回错误
func validateRasterForEncode(r *Raster) error {
	if r == nil || r.Width <= 0 || r.Height <= 0 {
		return formatErr("encoder", "invalid raster dimensions")
	}
	if r.ColorChannels != 1 && r.ColorChannels != 3 {
		return formatErr("encoder", "invalid raster color channel count")
	}
	hi, nPixU := bits.Mul(uint(r.Width), uint(r.Height))
	if hi != 0 || nPixU > uint(int(^uint(0)>>1)) {
		return formatErr("encoder", "raster dimensions overflow")
	}
	nPix := int(nPixU)
	totalCh := r.ColorChannels + len(r.ExtraChannels)
	hasFloat := len(r.Planes) >= totalCh
	if hasFloat {
		for c := range totalCh {
			if len(r.Planes[c]) < nPix {
				hasFloat = false
				break
			}
		}
	}
	hasInt := len(r.IntPlanes) >= totalCh
	if hasInt {
		for c := range totalCh {
			if len(r.IntPlanes[c]) < nPix {
				hasInt = false
				break
			}
		}
	}
	if !hasFloat && !hasInt {
		return formatErr("encoder", "incomplete raster planes")
	}
	return nil
}

// checkCanvasMemoryLimit 使用无溢出64位乘法估算编码画布内存占用并校验Limits.MaxMemoryBytes上限
// 入参: limits 资源上限配置, w 画布宽度, h 画布高度, totalCh 总通道数, detail 超限错误说明
// 返回: error 乘法溢出或超出内存上限时返回错误
func checkCanvasMemoryLimit(limits Limits, w, h, totalCh uint64, detail string) error {
	hi1, pix := bits.Mul64(w, h)
	hi2, chPix := bits.Mul64(pix, totalCh)
	hi3, bytesNeed := bits.Mul64(chPix, 4)
	if hi1 != 0 || hi2 != 0 || hi3 != 0 {
		bytesNeed = math.MaxUint64
	}
	return checkLimitsMemory(limits, bytesNeed, detail)
}

// insertOpaqueAlpha 克隆光栅并在指定扩展通道位置插入全不透明Alpha通道（浮点与可选整数平面）
// 入参: r 源光栅图像, idx 目标扩展通道插入位置, ec Alpha扩展通道元数据, fallbackBD 当ec位深为零时的回退主位深
// 返回: *Raster 插入Alpha通道后的新光栅副本
func insertOpaqueAlpha(r *Raster, idx int, ec ExtraChannelInfo, fallbackBD BitDepth) *Raster {
	cp := r.Clone()
	if ec.BitDepth.BitsPerSample == 0 {
		ec.BitDepth = fallbackBD
		if ec.BitDepth.BitsPerSample == 0 {
			ec.BitDepth = cp.BitDepth
		}
		if ec.BitDepth.BitsPerSample == 0 {
			ec.BitDepth.BitsPerSample = 8
		}
	}
	if idx < 0 || idx > len(cp.ExtraChannels) {
		idx = len(cp.ExtraChannels)
	}
	nPix := cp.Width * cp.Height
	cp.ExtraChannels = append(cp.ExtraChannels, ExtraChannelInfo{})
	copy(cp.ExtraChannels[idx+1:], cp.ExtraChannels[idx:])
	cp.ExtraChannels[idx] = ec
	pPos := cp.ColorChannels + idx
	if len(cp.Planes) > 0 {
		ap := make([]float32, nPix)
		for k := range nPix {
			ap[k] = 1.0
		}
		if pPos <= len(cp.Planes) {
			cp.Planes = append(cp.Planes, nil)
			copy(cp.Planes[pPos+1:], cp.Planes[pPos:])
			cp.Planes[pPos] = ap
		} else {
			cp.Planes = append(cp.Planes, ap)
		}
	}
	if len(cp.IntPlanes) == cp.ColorChannels+len(cp.ExtraChannels)-1 && !ec.BitDepth.FloatSample {
		ai := make([]int32, nPix)
		maxVal := floatToModularInt(1.0, ec.BitDepth)
		for k := range nPix {
			ai[k] = maxVal
		}
		cp.IntPlanes = append(cp.IntPlanes, nil)
		copy(cp.IntPlanes[pPos+1:], cp.IntPlanes[pPos:])
		cp.IntPlanes[pPos] = ai
	}
	return cp
}

// hasWideOrFloatBitDepth 判断码流头的主通道或任意扩展通道是否采用浮点或超过30位宽整数位深
// 入参: hdr 码流头配置
// 返回: bool 是否存在浮点或超宽整数通道
func hasWideOrFloatBitDepth(hdr *codestreamHeader) bool {
	if hdr.bitDepth.FloatSample || hdr.bitDepth.BitsPerSample >= 31 {
		return true
	}
	for _, ec := range hdr.extraChannels {
		if ec.BitDepth.FloatSample || ec.BitDepth.BitsPerSample >= 31 {
			return true
		}
	}
	return false
}

// hasWideIntOrFloat32BitDepth 判断码流头的主通道或任意扩展通道是否采用超16位浮点或超30位宽整数位深
// 入参: hdr 码流头配置
// 返回: bool 是否存在易致32位预测溢出的超宽或单精度浮点通道
func hasWideIntOrFloat32BitDepth(hdr *codestreamHeader) bool {
	if (hdr.bitDepth.FloatSample && hdr.bitDepth.BitsPerSample > 16) || hdr.bitDepth.BitsPerSample >= 31 {
		return true
	}
	for _, ec := range hdr.extraChannels {
		if (ec.BitDepth.FloatSample && ec.BitDepth.BitsPerSample > 16) || ec.BitDepth.BitsPerSample >= 31 {
			return true
		}
	}
	return false
}

// encodeModularCodestream 将光栅图像按Modular模式编码为完整JXL裸码流
// 入参: ctx 取消与超时控制Context, raster 待编码光栅图像, opts 编码选项
// 返回: []byte 完整JXL裸码流字节, *codestreamHeader 生成的码流头, error 编码错误
func encodeModularCodestream(ctx context.Context, raster *Raster, opts EncodeOptions) ([]byte, *codestreamHeader, error) {
	useXYB := shouldUseXYB(raster, opts, true)
	hdr := buildCodestreamHeaderFromRaster(raster, opts, useXYB)
	bw := newBitWriter(min(raster.Width*raster.Height+256, 4<<20))
	if err := writeCodestreamHeader(bw, hdr); err != nil {
		return nil, nil, err
	}
	if hdr.havePreview && opts.Preview != nil {
		if err := writePreviewFrame(ctx, bw, opts.Preview, hdr, true, opts); err != nil {
			return nil, nil, err
		}
	}
	fh := buildFrameHeaderForRaster(raster, hdr, opts, true, true, 0, 0, "", BlendingInfo{Mode: BlendReplace}, false, 0, 0, 0)
	atlas, feat, err := buildFeaturesForMainFrame(opts, hdr, fh, 0)
	if err != nil {
		return nil, nil, err
	}
	if atlas != nil {
		if err := writePatchRefFrame(ctx, bw, atlas, hdr, true, opts, 0); err != nil {
			return nil, nil, err
		}
	}
	chans, mcfg := buildModularChannelsAndConfig(raster, hdr, fh, opts)
	sections, err := encodeModularFrameSections(ctx, chans, mcfg, fh, hdr, feat, opts.Workers)
	if err != nil {
		return nil, nil, err
	}
	if err := writeFrameWithSections(bw, fh, hdr, sections, opts.CenterFirst, opts.CenterPoint); err != nil {
		return nil, nil, err
	}
	return bw.bytes(), hdr, nil
}

// encodeVarDCTCodestream 将光栅图像按VarDCT模式编码为完整JXL裸码流
// 入参: ctx 取消与超时控制Context, raster 待编码光栅图像, opts 编码选项
// 返回: []byte 完整JXL裸码流字节, *codestreamHeader 生成的码流头, error 编码错误
func encodeVarDCTCodestream(ctx context.Context, raster *Raster, opts EncodeOptions) ([]byte, *codestreamHeader, error) {
	useXYB := shouldUseXYB(raster, opts, false)
	hdr := buildCodestreamHeaderFromRaster(raster, opts, useXYB)
	bw := newBitWriter(min(raster.Width*raster.Height/2+512, 4<<20))
	if err := writeCodestreamHeader(bw, hdr); err != nil {
		return nil, nil, err
	}
	if hdr.havePreview && opts.Preview != nil {
		if err := writePreviewFrame(ctx, bw, opts.Preview, hdr, false, opts); err != nil {
			return nil, nil, err
		}
	}
	fh := buildFrameHeaderForRaster(raster, hdr, opts, false, true, 0, 0, "", BlendingInfo{Mode: BlendReplace}, false, 0, 0, 0)
	atlas, feat, err := buildFeaturesForMainFrame(opts, hdr, fh, 0)
	if err != nil {
		return nil, nil, err
	}
	if atlas != nil {
		if err := writePatchRefFrame(ctx, bw, atlas, hdr, false, opts, 0); err != nil {
			return nil, nil, err
		}
	}
	if err := encodeVarDCTFrameWithOptionalLF(ctx, bw, raster, hdr, fh, opts, feat); err != nil {
		return nil, nil, err
	}
	return bw.bytes(), hdr, nil
}

// cloneEncodeOptions 深拷贝EncodeOptions结构体中的所有切片与指针字段，防止帧副本修改污染原始配置
// 入参: src 待拷贝的编码选项
// 返回: EncodeOptions 深拷贝后的独立编码选项副本
func cloneEncodeOptions(src EncodeOptions) EncodeOptions {
	cp := src
	if len(src.ECDistance) > 0 {
		cp.ECDistance = append([]float32(nil), src.ECDistance...)
	}
	if len(src.ECUpsampling) > 0 {
		cp.ECUpsampling = append([]uint32(nil), src.ECUpsampling...)
	}
	if src.UpsamplingWeights != nil {
		uw := *src.UpsamplingWeights
		cp.UpsamplingWeights = &uw
	}
	if src.ColorEncoding != nil {
		ce := *src.ColorEncoding
		cp.ColorEncoding = &ce
	}
	if len(src.ICCProfile) > 0 {
		cp.ICCProfile = append([]byte(nil), src.ICCProfile...)
	}
	if src.ToneMapping != nil {
		tm := *src.ToneMapping
		cp.ToneMapping = &tm
	}
	if src.OpsinInverseMatrix != nil {
		oim := *src.OpsinInverseMatrix
		cp.OpsinInverseMatrix = &oim
	}
	if src.RestorationFilter != nil {
		rf := *src.RestorationFilter
		cp.RestorationFilter = &rf
	}
	if src.Preview != nil {
		cp.Preview = src.Preview.Clone()
	}
	if src.CenterPoint != nil {
		pt := *src.CenterPoint
		cp.CenterPoint = &pt
	}
	if src.NoiseLUT != nil {
		nl := *src.NoiseLUT
		cp.NoiseLUT = &nl
	}
	if len(src.Splines) > 0 {
		cp.Splines = make([]Spline, len(src.Splines))
		for i, sp := range src.Splines {
			spCopy := sp
			if len(sp.Points) > 0 {
				spCopy.Points = append([][2]float64(nil), sp.Points...)
			}
			cp.Splines[i] = spCopy
		}
	}
	if len(src.Patches) > 0 {
		cp.Patches = make([]PatchSpec, len(src.Patches))
		for i, ps := range src.Patches {
			psCopy := ps
			if ps.Source != nil {
				psCopy.Source = ps.Source.Clone()
			}
			if len(ps.Placements) > 0 {
				psCopy.Placements = append([]PatchPlacement(nil), ps.Placements...)
			}
			cp.Patches[i] = psCopy
		}
	}
	if len(src.Exif) > 0 {
		cp.Exif = append([]byte(nil), src.Exif...)
	}
	if len(src.Exifs) > 0 {
		cp.Exifs = make([][]byte, len(src.Exifs))
		for i, b := range src.Exifs {
			cp.Exifs[i] = append([]byte(nil), b...)
		}
	}
	if len(src.ExifTIFFOffsets) > 0 {
		cp.ExifTIFFOffsets = append([]uint32(nil), src.ExifTIFFOffsets...)
	}
	if len(src.XML) > 0 {
		cp.XML = make([][]byte, len(src.XML))
		for i, b := range src.XML {
			cp.XML[i] = append([]byte(nil), b...)
		}
	}
	if len(src.JUMBF) > 0 {
		cp.JUMBF = make([][]byte, len(src.JUMBF))
		for i, b := range src.JUMBF {
			cp.JUMBF[i] = append([]byte(nil), b...)
		}
	}
	if src.GainMap != nil {
		gm := *src.GainMap
		gm.Metadata = append([]byte(nil), gm.Metadata...)
		gm.AltICC = append([]byte(nil), gm.AltICC...)
		gm.Codestream = append([]byte(nil), gm.Codestream...)
		cp.GainMap = &gm
	}
	if len(src.ExtraBoxes) > 0 {
		cp.ExtraBoxes = make([]Box, len(src.ExtraBoxes))
		for i, b := range src.ExtraBoxes {
			cp.ExtraBoxes[i] = Box{
				Type:       b.Type,
				Compressed: b.Compressed,
				Data:       append([]byte(nil), b.Data...),
			}
		}
	}
	return cp
}
