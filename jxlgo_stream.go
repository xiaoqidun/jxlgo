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
	"encoding/binary"
	"errors"
	"image"
	"io"
	"math"
	"math/bits"
	"strings"
	"sync"
)

// PushDecoder 表示支持增量分片喂入与真增量分段解码的Push流式JXL解码器，适用于网络渐进渲染与O(N)动画流式解包
type PushDecoder struct {
	stepMu           sync.Mutex
	mu               sync.Mutex
	opts             DecodeOptions
	closeCtx         context.Context
	closeCancel      context.CancelFunc
	ext              *pushBoxExtractor
	hdr              *codestreamHeader
	st               decodeSessionState
	inFlight         *pushInFlightFrame
	eof              bool
	closed           bool
	infoSent         bool
	previewHandled   bool
	allFramesEmitted bool
	done             bool
	info             *Info
	preview          *Raster
	raster           *Raster
	curFrame         *Frame
	emittedFrames    int
	lastMetaBoxes    int
}

// StreamEncoder 表示支持单帧前瞻与O(1)流式容器尾写jxli索引的逐帧动画编码器
type StreamEncoder struct {
	mu            sync.Mutex
	w             io.Writer
	info          Info
	opts          EncodeOptions
	closed        bool
	initialized   bool
	stickyErr     error
	useModular    bool
	useXYB        bool
	writtenLevel  uint8
	needContainer bool
	jxlpIdx       uint32
	canvasW       int
	canvasH       int
	hdr           *codestreamHeader
	protoColorCh  int
	protoBitDepth BitDepth
	protoExtra    []ExtraChannelInfo
	alphaIdx      int
	writtenBytes  uint64
	emittedBytes  uint64
	invisPixels   uint64
	pending       *streamPendingFrame
	frameCount    int
	savedSlot     [4]bool
	userSlot      [4]bool
	idxEntries    []streamIndexEntry
	accDur        uint64
	accFrames     uint64
}

// pushBoxExtractor 实现面向PushDecoder的流式ISOBMFF容器增量拆包器，随解析即释放已消费盒载荷
type pushBoxExtractor struct {
	format          Format
	rawBuf          []byte
	rawPos          int
	rawOffset       int64
	totalFed        uint64
	pc              *parsedContainer
	boxIdx          int
	minorVersion    uint32
	seenFtyp        bool
	seenCodestream  bool
	seenJxll        bool
	seenJxlc        bool
	seenJxlp        bool
	seenJxlpEnd     bool
	seenJxli        bool
	nextJxlpIdx     uint32
	jxlpLastIdx     uint32
	jxlpPending     map[uint32][]byte
	jxlpMem         uint64
	usedMem         uint64
	inCSBox         bool
	inCSRem         uint64
	inCSUnbounded   bool
	csBuf           []byte
	csPos           int
	pendingWarnings []Diagnostic
}

// pushInFlightFrame 保存单个物理帧增量解码期间的跨Step持久状态，确保每个TOC分段最多解码一次
type pushInFlightFrame struct {
	fh               *frameHeader
	toc              *frameTOC
	numGroups        int
	numLFGroups      int
	numSections      int
	lfGlobalDone     bool
	lfDequant        [3]float32
	baseCorrX        float64
	baseCorrB        float64
	patches          []patchEntry
	splines          *splinesData
	noise            noiseParams
	vd               *vardctFrameData
	globalTree       *maTree
	gmod             *modularImage
	lfGroupsDone     []bool
	lfGroupsCount    int
	lfSmoothed       bool
	hfGlobalDone     bool
	passGroupsDone   [][]bool
	passDoneCount    []int
	totalACDone      int
	lastMilestoneKey uint64
}

// streamPendingFrame 暂存单帧前瞻缓冲中的待编码帧数据与混合参数
type streamPendingFrame struct {
	frame    Frame
	raster   *Raster
	haveCrop bool
	blend    BlendingInfo
	ecBlend  []BlendingInfo
	saveRef  uint8
}

// streamIndexEntry 记录流式编码阶段候选jxli关键帧的偏移、累计时长与活跃参考槽位状态
type streamIndexEntry struct {
	offset      uint64
	duration    uint64
	frameCount  uint64
	writtenMask uint8
}

// NewPushDecoder 创建新的增量Push流式JXL解码器并校验解码选项
// 入参: opts 可选解码选项
// 返回: *PushDecoder 初始化后的流式解码器, error 选项非法时返回错误
func NewPushDecoder(opts *DecodeOptions) (*PushDecoder, error) {
	var o DecodeOptions
	if opts != nil {
		o = *opts
	}
	if err := validateDecodeOptions(o); err != nil {
		return nil, err
	}
	o.Warning = syncWarningFunc(o.Warning)
	cctx, cancel := context.WithCancel(context.Background())
	return &PushDecoder{
		opts:        o,
		closeCtx:    cctx,
		closeCancel: cancel,
		ext:         newPushBoxExtractor(),
	}, nil
}

// NewStreamEncoder 创建流式逐帧JXL动画编码器，按需直写裸码流或流式jxlp容器并在Close尾部追加jxli索引
// 入参: w 输出写入器, info 动画画布与时序元信息（宽高为零时自动从首帧推导）, opts 可选编码选项
// 返回: *StreamEncoder 初始化后的流式编码器, error 写入器为空、参数非法或画布尺寸超限时返回错误
func NewStreamEncoder(w io.Writer, info Info, opts *EncodeOptions) (*StreamEncoder, error) {
	if w == nil {
		return nil, formatErr("encoder", "nil writer")
	}
	var o EncodeOptions
	if opts != nil {
		o = *opts
	}
	o = inheritEncodeOptionsFromInfo(o, info)
	if err := validateEncodeOptions(o); err != nil {
		return nil, err
	}
	for _, b := range o.ExtraBoxes {
		if isReservedCoreBoxType(b.Type) {
			return nil, formatErr("container", "reserved core box type not allowed in ExtraBoxes")
		}
	}
	if len(o.Exif) > 0 && uint64(o.ExifTIFFOffset) > uint64(len(o.Exif)) {
		return nil, formatErr("container", "Exif tiff_header_offset exceeds payload")
	}
	for i, ex := range o.Exifs {
		if len(ex) == 0 {
			continue
		}
		var off uint32
		if i < len(o.ExifTIFFOffsets) {
			off = o.ExifTIFFOffsets[i]
		} else if i == 0 && len(o.Exif) == 0 {
			off = o.ExifTIFFOffset
		}
		if uint64(off) > uint64(len(ex)) {
			return nil, formatErr("container", "Exif tiff_header_offset exceeds payload")
		}
	}
	if o.GainMap != nil {
		if err := validateGainMap(o.GainMap, o.Limits); err != nil {
			return nil, err
		}
	}
	if info.Width > 0 && info.Height > 0 {
		if err := checkLimitsPixels(o.Limits, uint64(info.Width), uint64(info.Height)); err != nil {
			return nil, err
		}
	}
	return &StreamEncoder{
		w:        w,
		info:     info,
		opts:     o,
		alphaIdx: -1,
	}, nil
}

// newPushBoxExtractor 创建新的增量容器拆包器实例
// 返回: *pushBoxExtractor 初始化后的容器拆包器
func newPushBoxExtractor() *pushBoxExtractor {
	return &pushBoxExtractor{
		pc: &parsedContainer{level: 5},
	}
}

// advanceInFlightSections 增量解码当前未完成帧中新到达的LFGlobal、LFGroup、HFGlobal与PassGroup分段
// 入参: ctx 取消控制Context, inf 帧增量解码状态, payload 当前已到达载荷切片, hdr 码流头, st 解码会话状态, opts 解码选项
// 返回: int 生效的最大Pass数量, error 解码错误
func advanceInFlightSections(
	ctx context.Context,
	inf *pushInFlightFrame,
	payload []byte,
	hdr *codestreamHeader,
	st *decodeSessionState,
	opts DecodeOptions,
) (int, error) {
	fh := inf.fh
	toc := inf.toc
	codedW, codedH := fh.codedSize()
	sectionAvail := func(secIdx int) bool {
		off := toc.offsets[secIdx]
		sz := uint64(toc.sizes[secIdx])
		return off <= uint64(len(payload)) && sz <= uint64(len(payload))-off
	}
	sectionBR := func(secIdx int) *bitReader {
		off := toc.offsets[secIdx]
		sz := uint64(toc.sizes[secIdx])
		return newBitReader(payload[off : off+sz])
	}
	if !inf.lfGlobalDone {
		if !sectionAvail(0) {
			return 0, nil
		}
		lfGlobalBR := sectionBR(0)
		var err error
		if fh.flags&FlagPatches != 0 {
			padW, padH := codedW, codedH
			if fh.encoding == EncodingVarDCT {
				padW = ((codedW + 7) / 8) * 8
				padH = ((codedH + 7) / 8) * 8
			}
			inf.patches, err = decodePatchesCtx(ctx, lfGlobalBR, hdr, padW, padH, opts.Limits)
			if err != nil {
				return 0, err
			}
			if opts.StrictLevel && st.strictLevel == 5 {
				maxL5Patches := min(uint64(1<<16), uint64(1024)+uint64(padW)*uint64(padH)/4)
				if uint64(len(inf.patches)) > maxL5Patches {
					return 0, formatErr("decoder", "patch count exceeds Level 5 limits")
				}
			}
		}
		if fh.flags&FlagSplines != 0 {
			inf.splines, err = decodeSplinesCtx(ctx, lfGlobalBR, codedW, codedH, opts.Limits)
			if err != nil {
				return 0, err
			}
			if opts.StrictLevel && st.strictLevel == 5 {
				if len(inf.splines.splines) > 10000 {
					return 0, formatErr("decoder", "spline count exceeds Level 5 limits")
				}
				var totalPts int
				for _, sp := range inf.splines.splines {
					totalPts += len(sp.points)
					if totalPts > 1<<20 {
						return 0, formatErr("decoder", "spline point count exceeds Level 5 limits")
					}
				}
			}
		}
		if fh.flags&FlagNoise != 0 {
			inf.noise, err = decodeNoiseParams(lfGlobalBR)
			if err != nil {
				return 0, err
			}
		}
		inf.lfDequant, err = readLFChannelDequant(lfGlobalBR)
		if err != nil {
			return 0, err
		}
		inf.baseCorrX = 0.0
		inf.baseCorrB = 1.0
		if fh.encoding == EncodingVarDCT {
			q, err := readQuantizer(lfGlobalBR)
			if err != nil {
				return 0, err
			}
			bctx, err := readBlockCtxMap(lfGlobalBR)
			if err != nil {
				return 0, err
			}
			corr, err := readLFChannelCorr(lfGlobalBR)
			if err != nil {
				return 0, err
			}
			inf.baseCorrX = float64(corr.baseCorrX)
			inf.baseCorrB = float64(corr.baseCorrB)
			inf.vd = initVarDCTFrameData(fh, inf.lfDequant, q, bctx, corr)
		}
		if inf.splines != nil {
			dequantizeSplines(inf.splines, inf.baseCorrX, inf.baseCorrB)
		}
		hasGlobalTree, err := lfGlobalBR.readBool()
		if err != nil {
			return 0, err
		}
		if hasGlobalTree {
			numCh := uint64(hdr.colorChannels() + len(hdr.extraChannels))
			if fh.doYCbCr || hdr.xybEncoded || fh.encoding == EncodingVarDCT {
				numCh = uint64(3 + len(hdr.extraChannels))
			}
			maxNodes := min(uint64(1<<22), max(uint64(1024), uint64(codedW)*uint64(codedH)*numCh/16+1024))
			if opts.StrictLevel && st.strictLevel == 5 {
				maxNodes = min(maxNodes, uint64(1<<20))
			}
			effLim := normalizeLimits(opts.Limits)
			if limitActive(effLim.MaxMemoryBytes) {
				maxNodes = min(maxNodes, max(uint64(64), effLim.MaxMemoryBytes/32))
			}
			inf.globalTree, err = decodeMATreeCtx(ctx, lfGlobalBR, int(maxNodes), opts.Limits)
			if err != nil {
				return 0, err
			}
		}
		inf.gmod = initGlobalModularImage(hdr, fh)
		if err := decodeModularSubstreamCtx(ctx, lfGlobalBR, inf.gmod, inf.globalTree, 0, fh.groupDim(), false, opts.Limits); err != nil {
			return 0, err
		}
		if fh.flags&FlagUseLFFrame != 0 {
			if err := applyLFFrameToChannels(inf.vd, inf.gmod, fh, hdr, st); err != nil {
				return 0, err
			}
		}
		inf.lfGroupsDone = make([]bool, inf.numLFGroups)
		mp := resolveMaxPasses(fh, opts, inf.vd != nil)
		if opts.Downsampling > 1 {
			reqMinShift := min(3, bits.TrailingZeros32(opts.Downsampling))
			reqModPasses := requiredPassesForModular(fh, inf.gmod, reqMinShift)
			if opts.MaxPasses > 0 && reqModPasses > opts.MaxPasses {
				reqModPasses = opts.MaxPasses
			}
			if reqModPasses > mp {
				mp = reqModPasses
			}
		}
		inf.passGroupsDone = make([][]bool, mp)
		inf.passDoneCount = make([]int, mp)
		for p := range mp {
			inf.passGroupsDone[p] = make([]bool, inf.numGroups)
		}
		inf.lfGlobalDone = true
	}
	maxPasses := len(inf.passGroupsDone)
	for lfg := range inf.numLFGroups {
		if err := ctx.Err(); err != nil {
			return maxPasses, err
		}
		if inf.lfGroupsDone[lfg] || !sectionAvail(1+lfg) {
			continue
		}
		lbr := sectionBR(1 + lfg)
		if inf.vd != nil {
			if err := decodeVarDCTLFGroupCtx(ctx, lbr, inf.vd, inf.gmod, inf.globalTree, fh, lfg, inf.numLFGroups, opts.Limits); err != nil {
				return maxPasses, err
			}
		} else {
			if err := decodeModularLFGroupCtx(ctx, lbr, inf.gmod, inf.globalTree, fh, lfg, inf.numLFGroups, opts.Limits); err != nil {
				return maxPasses, err
			}
		}
		inf.lfGroupsDone[lfg] = true
		inf.lfGroupsCount++
	}
	if inf.lfGroupsCount == inf.numLFGroups && !inf.lfSmoothed {
		for i := inf.gmod.nbMetaChannels; i < len(inf.gmod.channels); i++ {
			if inf.gmod.channels[i].hshift >= 3 && inf.gmod.channels[i].vshift >= 3 {
				if inf.gmod.channels[i].data == nil {
					inf.gmod.channels[i].data = make([]int32, inf.gmod.channels[i].w*inf.gmod.channels[i].h)
				}
				inf.gmod.channels[i].decoded = true
			}
		}
		if inf.vd != nil {
			applyAdaptiveLFSmoothing(inf.vd, fh)
		}
		inf.lfSmoothed = true
	}
	if inf.vd != nil && maxPasses > 0 && !inf.hfGlobalDone && inf.lfGroupsCount == inf.numLFGroups && sectionAvail(1+inf.numLFGroups) {
		if err := readVarDCTHFGlobal(ctx, sectionBR(1+inf.numLFGroups), inf.vd, inf.globalTree, fh, inf.numGroups, inf.numLFGroups, opts.Limits); err != nil {
			return maxPasses, err
		}
		inf.hfGlobalDone = true
	}
	if inf.lfGroupsCount == inf.numLFGroups && (inf.vd == nil || inf.hfGlobalDone) {
		for i := inf.gmod.nbMetaChannels; i < len(inf.gmod.channels); i++ {
			if !inf.gmod.channels[i].decoded && inf.gmod.channels[i].data == nil {
				inf.gmod.channels[i].data = make([]int32, inf.gmod.channels[i].w*inf.gmod.channels[i].h)
			}
		}
		for p := range maxPasses {
			passBase := 2 + inf.numLFGroups + p*inf.numGroups
			var readyGroups []int
			for g := range inf.numGroups {
				if !inf.passGroupsDone[p][g] && sectionAvail(passBase+g) {
					readyGroups = append(readyGroups, g)
				}
			}
			if len(readyGroups) == 0 {
				continue
			}
			done := make([]bool, len(readyGroups))
			err := runWorkers(ctx, opts.Workers, len(readyGroups), func(runCtx context.Context, idx int) error {
				if err := runCtx.Err(); err != nil {
					return err
				}
				g := readyGroups[idx]
				pbr := sectionBR(passBase + g)
				if inf.vd != nil {
					if err := decodeVarDCTPassGroup(pbr, inf.vd, fh, p, g); err != nil {
						return err
					}
				}
				if err := decodeModularGroupCtx(runCtx, pbr, inf.gmod, inf.globalTree, fh, p, g, inf.numGroups, inf.numLFGroups, opts.Limits); err != nil {
					return err
				}
				done[idx] = true
				return nil
			})
			for idx, g := range readyGroups {
				if done[idx] {
					inf.passGroupsDone[p][g] = true
					inf.passDoneCount[p]++
					inf.totalACDone++
				}
			}
			if err != nil {
				return maxPasses, err
			}
		}
	}
	return maxPasses, nil
}

// cloneModularForPreview 深复制Modular图像结构与通道数据供渐进快照执行无损逆变换而不污染在途解码状态
// 入参: src 源Modular图像
// 返回: *modularImage 可安全执行逆变换的独立副本
func cloneModularForPreview(src *modularImage) *modularImage {
	cp := &modularImage{
		nbMetaChannels: src.nbMetaChannels,
		wp:             src.wp,
		bitDepth:       src.bitDepth,
		transforms:     append([]modularTransform(nil), src.transforms...),
		channels:       make([]modularChannel, len(src.channels)),
	}
	for i, ch := range src.channels {
		cCopy := ch
		if ch.w > 0 && ch.h > 0 {
			cCopy.data = make([]int32, ch.w*ch.h)
			if len(ch.data) > 0 {
				copy(cCopy.data, ch.data)
			}
		}
		cp.channels[i] = cCopy
	}
	return cp
}

// renderInFlightPlanes 从在途或已完成的pushInFlightFrame重建输出Raster，commitRefs为真时更新参考帧槽位
// 入参: ctx 控制取消的Context, inf 帧增量解码状态, fh 生效帧头, hdr 码流头, st 解码会话状态, opts 解码选项, outROI 可选输出裁剪矩形, commitRefs 是否提交参考帧并直接消费在途状态
// 返回: *Raster 重建后的光栅图像, error 重建或色彩转换错误
func renderInFlightPlanes(
	ctx context.Context,
	inf *pushInFlightFrame,
	fh *frameHeader,
	hdr *codestreamHeader,
	st *decodeSessionState,
	opts DecodeOptions,
	outROI *image.Rectangle,
	commitRefs bool,
) (*Raster, error) {
	codedW, codedH := fh.codedSize()
	gmod := inf.gmod
	if !commitRefs {
		gmod = cloneModularForPreview(inf.gmod)
	} else {
		for i := range gmod.channels {
			if gmod.channels[i].data == nil && gmod.channels[i].w > 0 && gmod.channels[i].h > 0 {
				gmod.channels[i].data = make([]int32, gmod.channels[i].w*gmod.channels[i].h)
			}
		}
	}
	if err := applyInverseTransforms(gmod); err != nil {
		return nil, err
	}
	numColor := hdr.colorChannels()
	if fh.doYCbCr || hdr.xybEncoded || inf.vd != nil {
		numColor = 3
	}
	numExtra := len(hdr.extraChannels)
	planes := make([][]float32, numColor+numExtra)
	ws := make([]int, numColor+numExtra)
	hs := make([]int, numColor+numExtra)
	var rawIntPlanes [][]int32
	preserveInt := commitRefs && inf.vd == nil && !hdr.xybEncoded && !fh.doYCbCr && !hdr.bitDepth.FloatSample &&
		fh.upsampling == 1 && !fh.restoration.Gaborish && fh.restoration.EPFIters == 0 &&
		fh.flags&(FlagPatches|FlagSplines|FlagNoise|FlagUseLFFrame) == 0 && fh.resetsCanvas && fh.frameType == FrameRegular &&
		fh.x0 == 0 && fh.y0 == 0 && fh.width == hdr.width && fh.height == hdr.height
	if preserveInt {
		for _, ebi := range fh.ecBlendingInfo {
			if ebi.Mode != BlendReplace {
				preserveInt = false
				break
			}
		}
	}
	if preserveInt {
		rawIntPlanes = make([][]int32, numColor+numExtra)
	}
	extraModStart := numColor
	if inf.vd != nil {
		extraModStart = 0
		vp, vws, vhs, err := reconstructVarDCTPlanes(ctx, inf.vd, fh, hdr, opts.Workers)
		if err != nil {
			return nil, err
		}
		for c := range 3 {
			planes[c] = vp[c]
			ws[c] = vws[c]
			hs[c] = vhs[c]
		}
	} else {
		if len(gmod.channels) < numColor+numExtra {
			return nil, formatErr("modular", "decoded channel count too small")
		}
		if hdr.xybEncoded {
			yCh := gmod.channels[0].data
			xCh := gmod.channels[1].data
			bCh := gmod.channels[2].data
			n := codedW * codedH
			if len(yCh) < n || len(xCh) < n || len(bCh) < n {
				return nil, formatErr("modular", "decoded XYB channel dimensions mismatch")
			}
			px := make([]float32, n)
			py := make([]float32, n)
			pb := make([]float32, n)
			mx, my, mb := inf.lfDequant[0], inf.lfDequant[1], inf.lfDequant[2]
			for i := range n {
				yv := float32(yCh[i])
				px[i] = float32(xCh[i]) * mx
				py[i] = yv * my
				pb[i] = (float32(bCh[i]) + yv) * mb
			}
			planes[0], planes[1], planes[2] = px, py, pb
			ws[0], ws[1], ws[2] = codedW, codedW, codedW
			hs[0], hs[1], hs[2] = codedH, codedH, codedH
		} else {
			for c := range numColor {
				ch := &gmod.channels[c]
				if len(ch.data) < ch.w*ch.h {
					return nil, formatErr("modular", "decoded color channel data truncated")
				}
				p := make([]float32, ch.w*ch.h)
				if fh.doYCbCr && !hdr.bitDepth.FloatSample {
					convertModularSignedIntRangeToFloat(p, ch.data, hdr.bitDepth)
				} else {
					for i := range p {
						p[i] = modularIntToFloat(ch.data[i], hdr.bitDepth)
					}
				}
				planes[c] = p
				ws[c] = ch.w
				hs[c] = ch.h
				if preserveInt {
					rawIntPlanes[c] = ch.data
				}
			}
		}
	}
	if len(gmod.channels) < extraModStart+numExtra {
		return nil, formatErr("modular", "decoded extra channel count too small")
	}
	for e := range numExtra {
		ch := &gmod.channels[extraModStart+e]
		ec := hdr.extraChannels[e]
		if len(ch.data) < ch.w*ch.h {
			return nil, formatErr("modular", "decoded extra channel data truncated")
		}
		p := make([]float32, ch.w*ch.h)
		for i := range p {
			p[i] = modularIntToFloat(ch.data[i], ec.BitDepth)
		}
		planes[numColor+e] = p
		ws[numColor+e] = ch.w
		hs[numColor+e] = ch.h
		if preserveInt {
			if fh.ecUpsampling[e] == 1 && ec.DimShift == 0 && !ec.BitDepth.FloatSample {
				rawIntPlanes[numColor+e] = ch.data
			} else {
				preserveInt = false
				rawIntPlanes = nil
			}
		}
	}
	if fh.doYCbCr {
		applyJPEGUpsampling(planes, ws, hs, fh.jpegUpsampling, codedW, codedH)
	}
	if fh.restoration.Gaborish || fh.restoration.EPFIters > 0 {
		gabNonUniformGray := numColor == 1 && fh.restoration.Gaborish && fh.restoration.GabCustom && fh.restoration.EPFIters > 0 &&
			(fh.restoration.GabWeights[0] != fh.restoration.GabWeights[1] || fh.restoration.GabWeights[0] != fh.restoration.GabWeights[2])
		if gabNonUniformGray {
			tmp3 := [][]float32{
				planes[0],
				append([]float32(nil), planes[0]...),
				append([]float32(nil), planes[0]...),
			}
			applyGaborish(tmp3, codedW, codedH, fh.restoration, opts.Workers)
			applyEPF(tmp3, codedW, codedH, fh.restoration, false, nil, 0, opts.Workers)
			planes[0] = tmp3[0]
		} else {
			applyGaborish(planes[:numColor], codedW, codedH, fh.restoration, opts.Workers)
			if inf.vd != nil && numColor == 3 {
				applyEPF(planes[:3], codedW, codedH, fh.restoration, true, inf.vd.sigmaMap, inf.vd.blocksW, opts.Workers)
			} else {
				applyEPF(planes[:numColor], codedW, codedH, fh.restoration, false, nil, 0, opts.Workers)
			}
		}
	}
	frameW, frameH := int(fh.width), int(fh.height)
	if fh.upsampling == 1 {
		for e := range numExtra {
			chIdx := numColor + e
			if fh.ecUpsampling[e] > 1 || hdr.extraChannels[e].DimShift > 0 {
				planes[chIdx] = upsampleExtraChannelWithHeader(planes[chIdx], ws[chIdx], hs[chIdx], int(fh.ecUpsampling[e]), int(hdr.extraChannels[e].DimShift), frameW, frameH, hdr)
				ws[chIdx], hs[chIdx] = frameW, frameH
			}
		}
		if len(inf.patches) > 0 {
			padW, padH := frameW, frameH
			if inf.vd != nil {
				padW = ((frameW + 7) / 8) * 8
				padH = ((frameH + 7) / 8) * 8
			}
			if err := renderPatchesPadded(planes, numColor, frameW, frameH, padW, padH, inf.patches, st.refs, hdr); err != nil {
				return nil, err
			}
		}
		if inf.splines != nil && (numColor == 1 || numColor == 3) {
			if err := renderSplines(planes[:numColor], frameW, frameH, inf.splines); err != nil {
				return nil, err
			}
		}
	} else {
		if len(inf.patches) > 0 {
			if err := validateUpsampledPatches(inf.patches, fh, hdr, numExtra); err != nil {
				return nil, err
			}
			padW, padH := codedW, codedH
			if inf.vd != nil {
				padW = ((codedW + 7) / 8) * 8
				padH = ((codedH + 7) / 8) * 8
			}
			if err := renderPatchesPadded(planes, numColor, codedW, codedH, padW, padH, inf.patches, st.refs, hdr); err != nil {
				return nil, err
			}
		}
		if inf.splines != nil && (numColor == 1 || numColor == 3) {
			if err := renderSplines(planes[:numColor], codedW, codedH, inf.splines); err != nil {
				return nil, err
			}
		}
		for c := range numColor {
			planes[c] = upsamplePlaneWithHeader(planes[c], ws[c], hs[c], int(fh.upsampling), frameW, frameH, hdr)
			ws[c], hs[c] = frameW, frameH
		}
		for e := range numExtra {
			chIdx := numColor + e
			if fh.ecUpsampling[e] > 1 || hdr.extraChannels[e].DimShift > 0 {
				planes[chIdx] = upsampleExtraChannelWithHeader(planes[chIdx], ws[chIdx], hs[chIdx], int(fh.ecUpsampling[e]), int(hdr.extraChannels[e].DimShift), frameW, frameH, hdr)
				ws[chIdx], hs[chIdx] = frameW, frameH
			}
		}
	}
	if fh.flags&FlagNoise != 0 && (numColor == 1 || numColor == 3) {
		visIdx := st.visFrameIdx
		invisIdx := st.invisFrameIdx
		if !commitRefs {
			if fh.normalFrame && (fh.duration > 0 || fh.isLast) {
				visIdx++
				invisIdx = 0
			} else {
				invisIdx++
			}
		}
		renderNoise(planes[:numColor], frameW, frameH, fh.groupDim(), inf.noise, visIdx, invisIdx, inf.baseCorrX, inf.baseCorrB)
	}
	if commitRefs && fh.saveBeforeCT && (fh.frameType == FrameReferenceOnly || fh.canReference) {
		cp := make([][]float32, len(planes))
		for i, p := range planes {
			cp[i] = append([]float32(nil), p...)
		}
		st.refs[fh.saveAsReference] = &refFrameBuffer{width: frameW, height: frameH, numColor: numColor, savedBeforeCT: true, planes: cp}
		if err := checkSessionRefMemory(opts.Limits, st); err != nil {
			return nil, err
		}
		if fh.frameType == FrameReferenceOnly {
			return nil, nil
		}
	}
	convertedXYBToICC := false
	spotRenderedEarly := false
	if hdr.xybEncoded {
		applyXYBToLinearTarget(planes, hdr)
		if hdr.colorEncoding.ColorSpace == ColorSpaceGray {
			nextPlanes := make([][]float32, 1+numExtra)
			nextPlanes[0] = planes[0]
			copy(nextPlanes[1:], planes[3:])
			planes = nextPlanes
			numColor = 1
		}
		if opts.RenderSpotColor && !hdr.colorEncoding.WantICC && fh.normalFrame && (opts.Uncoalesced || (fh.resetsCanvas && (fh.duration > 0 || fh.isLast) && !fh.canReference)) {
			for _, ec := range hdr.extraChannels {
				if ec.Type == ExtraChannelSpotColor {
					renderSpotColors(planes, hdr, true)
					spotRenderedEarly = true
					rawIntPlanes = nil
					break
				}
			}
		}
		applyTargetTransferOETF(planes, hdr)
		needPreBlendICC := hdr.colorEncoding.WantICC && len(hdr.iccProfile) > 0 &&
			(st.usedPreBlendICC ||
				(fh.frameType == FrameReferenceOnly && !fh.saveBeforeCT) ||
				(!opts.Uncoalesced && (!fh.resetsCanvas || (fh.canReference && !fh.saveBeforeCT))))
		if needPreBlendICC {
			blendCMS := opts.CMS
			if blendCMS == nil {
				blendCMS = builtinCMS{limits: opts.Limits}
			}
			assocIdx := findAssocAlphaIdx(hdr.extraChannels, numColor, planes)
			if assocIdx >= 0 {
				scaleAssocAlphaPlanes(planes, numColor, hdr.extraChannels, assocIdx, false, true)
			}
			var cmsOK bool
			var cerr error
			planes, _, _, numColor, cmsOK, cerr = convertOutputColorSpaceWithLimits(ctx, planes, true, hdr, nil, nil, 0, blendCMS, numColor, opts.Limits)
			if cerr != nil {
				return nil, cerr
			}
			if assocIdx >= 0 {
				scaleAssocAlphaPlanes(planes, numColor, hdr.extraChannels, assocIdx, true, true)
			}
			convertedXYBToICC = cmsOK
			if commitRefs && cmsOK {
				st.usedPreBlendICC = true
			}
		}
	} else if fh.doYCbCr {
		ycbcrToRGB(planes[0], planes[1], planes[2])
	}
	if !hdr.xybEncoded && hdr.colorEncoding.ColorSpace == ColorSpaceGray && numColor == 3 {
		nextPlanes := make([][]float32, 1+numExtra)
		nextPlanes[0] = planes[0]
		copy(nextPlanes[1:], planes[3:])
		planes = nextPlanes
		numColor = 1
	}
	if commitRefs && fh.frameType == FrameReferenceOnly {
		cp := make([][]float32, len(planes))
		for i, p := range planes {
			cp[i] = append([]float32(nil), p...)
		}
		st.refs[fh.saveAsReference] = &refFrameBuffer{width: frameW, height: frameH, numColor: numColor, savedBeforeCT: false, planes: cp}
		if err := checkSessionRefMemory(opts.Limits, st); err != nil {
			return nil, err
		}
		return nil, nil
	}
	var canvas [][]float32
	var outW, outH int
	if opts.Uncoalesced {
		canvas = planes
		outW, outH = frameW, frameH
	} else {
		var err error
		canvas, err = blendFrameToCanvas(planes, fh, hdr, st.refs)
		if err != nil {
			return nil, err
		}
		outW, outH = int(hdr.width), int(hdr.height)
	}
	if commitRefs && fh.canReference && !fh.saveBeforeCT {
		cp := make([][]float32, len(canvas))
		for i, p := range canvas {
			cp[i] = append([]float32(nil), p...)
		}
		st.refs[fh.saveAsReference] = &refFrameBuffer{width: outW, height: outH, numColor: numColor, savedBeforeCT: false, planes: cp}
		if err := checkSessionRefMemory(opts.Limits, st); err != nil {
			return nil, err
		}
	}
	if commitRefs && !(opts.Uncoalesced || fh.duration > 0 || fh.isLast) {
		return nil, nil
	}
	return finishOutputRaster(ctx, canvas, rawIntPlanes, outW, outH, fh, hdr, opts, convertedXYBToICC, spotRenderedEarly, outROI)
}

// finishOutputRaster 执行专色叠加、目标色彩空间转换、解预乘、方向变换与输出裁剪生成最终Raster
// 入参: ctx 用于取消控制的Context, canvas 画布通道平面, rawIntPlanes 可选无损整数平面, outW 当前宽度, outH 当前高度, fh 帧头, hdr 码流头, opts 解码选项, convertedXYBToICC 是否已提前执行XYB到ICC转换, spotRenderedEarly 是否已在线性阶段完成专色渲染, outROI 可选输出裁剪矩形
// 返回: *Raster 最终输出光栅图像, error 取消、色彩转换或裁剪越界错误
func finishOutputRaster(
	ctx context.Context,
	canvas [][]float32,
	rawIntPlanes [][]int32,
	outW, outH int,
	fh *frameHeader,
	hdr *codestreamHeader,
	opts DecodeOptions,
	convertedXYBToICC bool,
	spotRenderedEarly bool,
	outROI *image.Rectangle,
) (*Raster, error) {
	isLinear := hdr.xybEncoded && hdr.colorEncoding.WantICC && !convertedXYBToICC
	if opts.RenderSpotColor && !spotRenderedEarly {
		hasSpot := false
		for _, ec := range hdr.extraChannels {
			if ec.Type == ExtraChannelSpotColor {
				hasSpot = true
				break
			}
		}
		if hasSpot {
			renderSpotColors(canvas, hdr, isLinear)
			rawIntPlanes = nil
		}
	}
	canvas, outCE, outICC, outColorCh, outExtra, rawIntPlanes, cerr := finalizeColorAndPremul(ctx, canvas, rawIntPlanes, hdr, opts, isLinear)
	if cerr != nil {
		return nil, cerr
	}
	if !opts.KeepOrientation && !opts.Uncoalesced && hdr.orientation > OrientationIdentity {
		srcW, srcH := outW, outH
		for i := range canvas {
			canvas[i], outW, outH = applyOrientationPlane(canvas[i], srcW, srcH, hdr.orientation)
		}
		if rawIntPlanes != nil {
			for i := range rawIntPlanes {
				rawIntPlanes[i], _, _ = applyOrientationPlane(rawIntPlanes[i], srcW, srcH, hdr.orientation)
			}
		}
	}
	res := &Raster{
		Width:              outW,
		Height:             outH,
		ColorChannels:      outColorCh,
		BitDepth:           hdr.bitDepth,
		ColorEncoding:      outCE,
		ICCProfile:         outICC,
		ToneMapping:        hdr.toneMapping,
		OpsinInverseMatrix: hdr.opsinMatrix,
		ExtraChannels:      outExtra,
		Planes:             canvas,
		IntPlanes:          rawIntPlanes,
	}
	if outROI != nil && !outROI.Empty() {
		targetRect := *outROI
		if opts.Uncoalesced && fh != nil {
			targetRect = outROI.Sub(image.Pt(int(fh.x0), int(fh.y0)))
		}
		cropRect := targetRect.Intersect(image.Rect(0, 0, res.Width, res.Height))
		if cropRect.Empty() {
			return nil, formatErr("decoder", "region outside decoded frame bounds")
		}
		res = cropRaster(res, cropRect)
	}
	return res, nil
}

// stepInFlightProgressive 增量推进在途多段帧解码，并在达成新渐进里程碑时渲染预览光栅
// 入参: ctx 取消控制Context, inf 在途帧状态, payload 当前已到达载荷, hdr 码流头, st 解码会话状态, opts 解码选项, outROI 可选输出裁剪矩形
// 返回: *Raster 新渐进预览图, bool 是否达成新里程碑, error 解码错误
func stepInFlightProgressive(
	ctx context.Context,
	inf *pushInFlightFrame,
	payload []byte,
	hdr *codestreamHeader,
	st *decodeSessionState,
	opts DecodeOptions,
	outROI *image.Rectangle,
) (*Raster, bool, error) {
	maxPasses, err := advanceInFlightSections(ctx, inf, payload, hdr, st, opts)
	if err != nil {
		return nil, false, err
	}
	if !inf.lfGlobalDone || inf.lfGroupsCount == 0 {
		return nil, false, nil
	}
	completedPasses := 0
	for p := range maxPasses {
		if inf.passDoneCount[p] >= inf.numGroups {
			completedPasses++
		}
	}
	var milestone uint64
	detail := opts.ProgressiveDetail
	switch {
	case detail == ProgressiveDC:
		if inf.lfGroupsCount == inf.numLFGroups {
			milestone = 1
		}
	case detail == ProgressivePass:
		if inf.lfGroupsCount == inf.numLFGroups {
			milestone = 1 + uint64(completedPasses)*16
		}
	case detail >= ProgressiveGroup:
		step := max(1, inf.numGroups/16)
		progUnits := inf.lfGroupsCount + inf.totalACDone
		milestone = uint64((progUnits + step - 1) / step)
	default:
		if inf.lfGroupsCount == inf.numLFGroups {
			totalSlots := max(1, inf.numGroups*max(1, maxPasses))
			quarter := uint64(inf.totalACDone * 4 / totalSlots)
			milestone = 1 + uint64(completedPasses)*8 + quarter
		}
	}
	if milestone == 0 || milestone <= inf.lastMilestoneKey {
		return nil, false, nil
	}
	r, err := renderInFlightPlanes(ctx, inf, inf.fh, hdr, st, opts, outROI, false)
	if err != nil {
		return nil, false, err
	}
	inf.lastMilestoneKey = milestone
	return r, r != nil, nil
}

// finalizeInFlightFrame 补齐在途帧尚未解码的尾部Section并一次性提交输出光栅与参考帧状态
// 入参: ctx 取消控制Context, inf 在途帧状态, payload 完整帧载荷, fh 生效帧头, hdr 码流头, st 解码会话状态, opts 解码选项, outROI 可选输出裁剪矩形
// 返回: *Raster 最终完整帧光栅图像, error 解码错误
func finalizeInFlightFrame(
	ctx context.Context,
	inf *pushInFlightFrame,
	payload []byte,
	fh *frameHeader,
	hdr *codestreamHeader,
	st *decodeSessionState,
	opts DecodeOptions,
	outROI *image.Rectangle,
) (*Raster, error) {
	if _, err := advanceInFlightSections(ctx, inf, payload, hdr, st, opts); err != nil {
		return nil, err
	}
	return renderInFlightPlanes(ctx, inf, fh, hdr, st, opts, outROI, true)
}

// renderLFFramePreview 将已解码完成的FrameLF缓冲双线性上采样至全图画布并经色彩与方向管线渲染为渐进预览图
// 入参: ctx 用于取消控制的Context, lfBuf 已解码的LF参考帧缓冲, hdr 码流头, opts 解码选项, outROI 可选输出裁剪矩形
// 返回: *Raster 上采样渲染后的预览光栅图像（参数不合法时返回nil）
func renderLFFramePreview(ctx context.Context, lfBuf *refFrameBuffer, hdr *codestreamHeader, opts DecodeOptions, outROI *image.Rectangle) *Raster {
	if lfBuf == nil || lfBuf.width <= 0 || lfBuf.height <= 0 || len(lfBuf.planes) == 0 {
		return nil
	}
	outW, outH := int(hdr.width), int(hdr.height)
	numColor := hdr.colorChannels()
	if hdr.xybEncoded || lfBuf.doYCbCr {
		numColor = 3
	}
	numExtra := len(hdr.extraChannels)
	if len(lfBuf.planes) < numColor {
		return nil
	}
	planes := make([][]float32, numColor+numExtra)
	for c := range numColor {
		sw, sh := lfBuf.width, lfBuf.height
		if c < len(lfBuf.widths) && c < len(lfBuf.heights) && lfBuf.widths[c] > 0 && lfBuf.heights[c] > 0 {
			sw, sh = lfBuf.widths[c], lfBuf.heights[c]
		}
		planes[c] = upsampleBilinearPlane(lfBuf.planes[c], sw, sh, outW, outH)
	}
	for e := range numExtra {
		srcIdx := lfBuf.numColor + e
		if srcIdx < len(lfBuf.planes) && len(lfBuf.planes[srcIdx]) > 0 {
			sw, sh := lfBuf.width, lfBuf.height
			if srcIdx < len(lfBuf.widths) && srcIdx < len(lfBuf.heights) && lfBuf.widths[srcIdx] > 0 && lfBuf.heights[srcIdx] > 0 {
				sw, sh = lfBuf.widths[srcIdx], lfBuf.heights[srcIdx]
			}
			planes[numColor+e] = upsampleBilinearPlane(lfBuf.planes[srcIdx], sw, sh, outW, outH)
		} else {
			p := make([]float32, outW*outH)
			if hdr.extraChannels[e].Type == ExtraChannelAlpha {
				for i := range p {
					p[i] = 1.0
				}
			}
			planes[numColor+e] = p
		}
	}
	if hdr.xybEncoded {
		applyXYBToLinearTarget(planes, hdr)
		if hdr.colorEncoding.ColorSpace == ColorSpaceGray {
			nextPlanes := make([][]float32, 1+numExtra)
			nextPlanes[0] = planes[0]
			copy(nextPlanes[1:], planes[3:])
			planes = nextPlanes
		}
		applyTargetTransferOETF(planes, hdr)
	} else if lfBuf.doYCbCr {
		ycbcrToRGB(planes[0], planes[1], planes[2])
		if hdr.colorEncoding.ColorSpace == ColorSpaceGray {
			nextPlanes := make([][]float32, 1+numExtra)
			nextPlanes[0] = planes[0]
			copy(nextPlanes[1:], planes[3:])
			planes = nextPlanes
		}
	}
	r, err := finishOutputRaster(ctx, planes, nil, outW, outH, nil, hdr, opts, false, false, outROI)
	if err != nil {
		return nil
	}
	return r
}

// upsampleBilinearPlane 使用双线性插值将低分辨率浮点平面放大至目标画布尺寸
// 入参: src 源浮点平面, sw 源宽度, sh 源高度, dw 目标宽度, dh 目标高度
// 返回: []float32 上采样后的浮点平面
func upsampleBilinearPlane(src []float32, sw, sh, dw, dh int) []float32 {
	out := make([]float32, dw*dh)
	if sw <= 0 || sh <= 0 || len(src) < sw*sh {
		return out
	}
	if sw == dw && sh == dh {
		copy(out, src[:dw*dh])
		return out
	}
	scaleX := float64(sw) / float64(dw)
	scaleY := float64(sh) / float64(dh)
	for y := range dh {
		fy := (float64(y)+0.5)*scaleY - 0.5
		if fy < 0 {
			fy = 0
		}
		y0 := int(math.Floor(fy))
		y1 := min(y0+1, sh-1)
		wy := fy - float64(y0)
		if y0 >= sh {
			y0 = sh - 1
			wy = 0
		}
		row0 := src[y0*sw:]
		row1 := src[y1*sw:]
		dOff := y * dw
		for x := range dw {
			fx := (float64(x)+0.5)*scaleX - 0.5
			if fx < 0 {
				fx = 0
			}
			x0 := int(math.Floor(fx))
			x1 := min(x0+1, sw-1)
			wx := fx - float64(x0)
			if x0 >= sw {
				x0 = sw - 1
				wx = 0
			}
			v0 := float64(row0[x0])*(1-wx) + float64(row0[x1])*wx
			v1 := float64(row1[x0])*(1-wx) + float64(row1[x1])*wx
			out[dOff+x] = float32(v0*(1-wy) + v1*wy)
		}
	}
	return out
}

// pushCheckSignaturePrefix 校验增量输入前缀是否可能为合法JXL裸码流或容器签名
// 入参: data 当前已累积字节缓冲, eof 输入是否已结束
// 返回: bool 是否已收集足够字节进入容器与头解析, error 前缀明确非法时返回格式错误
func pushCheckSignaturePrefix(data []byte, eof bool) (bool, error) {
	matchCS := true
	for i := 0; i < len(data) && i < len(jxlCodestreamSig); i++ {
		if data[i] != jxlCodestreamSig[i] {
			matchCS = false
			break
		}
	}
	matchCont := true
	for i := 0; i < len(data) && i < len(jxlContainerSig); i++ {
		if data[i] != jxlContainerSig[i] {
			matchCont = false
			break
		}
	}
	if !matchCS && !matchCont {
		return false, formatErr("container", "unrecognized JXL signature")
	}
	if matchCS && len(data) >= len(jxlCodestreamSig) {
		return true, nil
	}
	if matchCont && len(data) >= len(jxlContainerSig) {
		return true, nil
	}
	if eof {
		return false, formatErr("container", "truncated JXL signature")
	}
	return false, nil
}

// pushIsIncompleteErr 判断解析或解码错误是否由流式分片尚未完整到达所引起
// 入参: err 待判定的错误对象
// 返回: bool 错误是否属于可等待更多输入的截断错误
func pushIsIncompleteErr(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, ErrLimit) || errors.Is(err, ErrUnsupported) || errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return false
	}
	if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
		return true
	}
	var fe *FormatError
	if errors.As(err, &fe) {
		switch fe.Detail {
		case "unexpected end of bitstream",
			"unexpected end of data",
			"read past end of section",
			"skipBits past end of bitstream",
			"preview frame payload truncated",
			"truncated JXL container",
			"truncated box header",
			"truncated extended box size",
			"box extends past end of file",
			"truncated ftyp box",
			"truncated jxll box",
			"truncated brob box",
			"truncated jxlp box",
			"truncated jxlp index",
			"missing terminating jxlp box",
			"container missing codestream box",
			"truncated Exif box",
			"truncated gain map box",
			"truncated gain map metadata",
			"truncated gain map colour encoding",
			"truncated gain map ICC",
			"invalid frame count",
			"truncated tick unit",
			"truncated entry offset",
			"truncated entry duration",
			"truncated entry frame count",
			"truncated ICC header data",
			"empty brotli stream",
			"frame TOC total length exceeds remaining data",
			"truncated LFGlobal section",
			"truncated LF group section",
			"truncated HFGlobal section",
			"truncated pass group section",
			"codestream produced no visible frames":
			return true
		}
		if fe.Op == "brotli" && (strings.Contains(fe.Detail, "EOF") || strings.Contains(fe.Detail, "eof") || strings.Contains(fe.Detail, "truncated")) {
			return true
		}
		if (fe.Op == "icc" || fe.Op == "entropy") && (strings.Contains(fe.Detail, "unexpected end") || strings.Contains(fe.Detail, "truncated")) {
			return true
		}
	}
	return false
}

// buildStreamContainerPrefix 构造流式jxlp容器输出的前导签名、ftyp、jxll与元数据盒字节流
// 入参: level 目标容器档次（5或10）, o 编码选项
// 返回: []byte 容器前导字节流, error 元数据校验或压缩错误
func buildStreamContainerPrefix(level uint8, o EncodeOptions) ([]byte, error) {
	out := make([]byte, 0, 256)
	out = append(out, jxlContainerSig...)
	out = append(out, jxlFtypBox...)
	if level != 5 {
		out = appendBox(out, [4]byte{'j', 'x', 'l', 'l'}, []byte{level})
	}
	return appendContainerMetaBoxes(out, o.Exif, o.ExifTIFFOffset, o.Exifs, o.ExifTIFFOffsets, o.XML, o.JUMBF, o.GainMap, o.CompressMeta, o.BrotliEffort)
}

// streamFrameExceedsLevel5 判断流式编码单帧的尺寸、名称长度、分组移位、LF级数或帧率是否超出Level 5规范上限
// 入参: effW 帧有效宽度, effH 帧有效高度, name 帧名称, frameUseModular 是否采用Modular模式, fo 合并后的单帧编码选项, hdr 码流头, duration 帧时长
// 返回: bool 超出Level 5上限时返回true
func streamFrameExceedsLevel5(effW, effH uint64, name string, frameUseModular bool, fo EncodeOptions, hdr *codestreamHeader, duration uint32) bool {
	hiPix, framePix := bits.Mul64(effW, effH)
	if hiPix != 0 || effW > 1<<18 || effH > 1<<18 || framePix > 1<<28 || len(name) > 1071 {
		return true
	}
	if (frameUseModular && resolveGroupSizeShift(fo) > 1) || (!frameUseModular && fo.ProgressiveDC > 2) {
		return true
	}
	if len(fo.Patches) > 0 {
		maxL5Patches := min(uint64(1<<16), uint64(1024)+framePix/4)
		if uint64(len(fo.Patches)) > maxL5Patches {
			return true
		}
	}
	if len(fo.Splines) > 10000 {
		return true
	}
	if len(fo.Splines) > 0 {
		totalPts := 0
		for _, sp := range fo.Splines {
			totalPts += len(sp.Points)
		}
		if totalPts > 1<<20 {
			return true
		}
	}
	return hdr.haveAnimation && duration > 0 && frameDurationExceedsLevel5(duration, hdr.animation)
}

// Feed 向PushDecoder追加一段新的输入字节切片并受Limits.MaxInputBytes与MaxMemoryBytes约束
// 入参: chunk 新到达的压缩字节片段
// 返回: error 解码器已关闭、输入已结束或超出资源限制时返回错误
func (p *PushDecoder) Feed(chunk []byte) error {
	if p == nil {
		return ErrClosed
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return ErrClosed
	}
	if p.eof {
		return formatErr("stream", "input already finished")
	}
	if len(chunk) == 0 {
		return nil
	}
	total, carry := bits.Add64(p.ext.totalFed, uint64(len(chunk)), 0)
	if carry != 0 {
		return formatErr("stream", "input buffer overflow")
	}
	if err := checkLimitsInput(p.opts.Limits, total); err != nil {
		return err
	}
	curBufMem := p.ext.usedMem + p.ext.jxlpMem + uint64(p.ext.rawLen()) + uint64(len(p.ext.csBuf)-p.ext.csPos) + uint64(len(chunk))
	if err := checkLimitsMemory(p.opts.Limits, curBufMem, "push decoder buffer"); err != nil {
		return err
	}
	p.ext.totalFed = total
	p.ext.rawBuf = append(p.ext.rawBuf, chunk...)
	return nil
}

// FinishInput 通知PushDecoder输入流已到达末尾，后续Step将执行最终完整解码
func (p *PushDecoder) FinishInput() {
	if p == nil {
		return
	}
	p.mu.Lock()
	p.eof = true
	p.mu.Unlock()
}

// Step 驱动增量解码状态机向前推进一次，依次产出StreamBasicInfo、StreamPreview、StreamProgressive、StreamFrame与StreamComplete事件
// 入参: ctx 用于取消控制的Context
// 返回: StreamStatus 当前推进后的状态事件, error 取消、关闭、超限或确定性语法错误
func (p *PushDecoder) Step(ctx context.Context) (StreamStatus, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return StreamNeedMoreInput, err
	}
	if p == nil {
		return StreamNeedMoreInput, ErrClosed
	}
	p.stepMu.Lock()
	defer func() {
		p.mu.Lock()
		if p.closed {
			p.ext = newPushBoxExtractor()
			p.hdr = nil
			p.st = decodeSessionState{}
			p.inFlight.release()
			p.inFlight = nil
		}
		p.mu.Unlock()
		p.stepMu.Unlock()
	}()
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return StreamNeedMoreInput, ErrClosed
	}
	closeCtx := p.closeCtx
	eof := p.eof
	opts := p.opts
	ext := p.ext
	stepCtx, cancel := context.WithCancel(ctx)
	stopAfter := context.AfterFunc(closeCtx, cancel)
	defer func() {
		stopAfter()
		cancel()
	}()
	checkClosed := func() error {
		p.mu.Lock()
		cl := p.closed
		p.mu.Unlock()
		if cl {
			return ErrClosed
		}
		return stepCtx.Err()
	}
	containerWaitMore := func() bool {
		return ext.format == FormatContainer && !eof && (ext.rawLen() > 0 || ext.inCSBox || (ext.seenJxlp && !ext.seenJxlpEnd))
	}
	sigOK, pumpErr := ext.pumpCtx(stepCtx, eof, opts)
	var warnings []Diagnostic
	if len(ext.pendingWarnings) > 0 {
		warnings = ext.pendingWarnings
		ext.pendingWarnings = nil
	}
	emitWarnings := func() {
		if opts.Warning != nil {
			for _, d := range warnings {
				opts.Warning(d)
			}
		}
	}
	if pumpErr != nil {
		p.mu.Unlock()
		emitWarnings()
		if !eof && pushIsIncompleteErr(pumpErr) {
			return StreamNeedMoreInput, nil
		}
		return StreamNeedMoreInput, pumpErr
	}
	if p.hdr != nil && len(ext.pc.boxes) != p.lastMetaBoxes {
		inf := infoFromHeaderAndContainer(p.hdr, ext.pc, opts)
		p.info = &inf
		p.lastMetaBoxes = len(ext.pc.boxes)
	}
	if p.done {
		if containerWaitMore() {
			p.mu.Unlock()
			emitWarnings()
			return StreamNeedMoreInput, nil
		}
		p.mu.Unlock()
		emitWarnings()
		return StreamComplete, nil
	}
	if !sigOK {
		p.mu.Unlock()
		emitWarnings()
		return StreamNeedMoreInput, nil
	}
	if !p.infoSent {
		csAvail := ext.csBuf[ext.csPos:]
		if len(csAvail) == 0 {
			p.mu.Unlock()
			emitWarnings()
			if eof {
				return StreamNeedMoreInput, formatErr("container", "container missing codestream box")
			}
			return StreamNeedMoreInput, nil
		}
		br := newBitReader(csAvail)
		hdr, err := readCodestreamHeaderCtx(stepCtx, br, opts.Limits)
		if err != nil {
			p.mu.Unlock()
			emitWarnings()
			if !eof && pushIsIncompleteErr(err) {
				return StreamNeedMoreInput, nil
			}
			return StreamNeedMoreInput, err
		}
		if err := br.zeroPadToByte(); err != nil {
			p.mu.Unlock()
			emitWarnings()
			if !eof && pushIsIncompleteErr(err) {
				return StreamNeedMoreInput, nil
			}
			return StreamNeedMoreInput, err
		}
		if opts.StrictLevel {
			if err := validateStrictCodestreamLevel(hdr, ext.pc.level); err != nil {
				p.mu.Unlock()
				emitWarnings()
				return StreamNeedMoreInput, err
			}
		}
		ext.csPos += br.byteOffset()
		ext.compactCS()
		p.hdr = hdr
		lvl := ext.pc.level
		if lvl == 0 {
			lvl = 5
		}
		p.st = decodeSessionState{strictLevel: lvl}
		inf := infoFromHeaderAndContainer(hdr, ext.pc, opts)
		p.info = &inf
		p.lastMetaBoxes = len(ext.pc.boxes)
		p.infoSent = true
		p.mu.Unlock()
		emitWarnings()
		return StreamBasicInfo, nil
	}
	if p.allFramesEmitted {
		if containerWaitMore() {
			p.mu.Unlock()
			emitWarnings()
			return StreamNeedMoreInput, nil
		}
		p.done = true
		p.mu.Unlock()
		emitWarnings()
		return StreamComplete, nil
	}
	hdr := p.hdr
	if hdr.havePreview && !p.previewHandled {
		csAvail := ext.csBuf[ext.csPos:]
		if len(csAvail) == 0 {
			p.mu.Unlock()
			emitWarnings()
			if eof {
				if !opts.AllowPartialFiles {
					return StreamNeedMoreInput, formatErr("bitstream", "unexpected end of bitstream")
				}
				p.mu.Lock()
				if p.closed {
					p.mu.Unlock()
					return StreamNeedMoreInput, ErrClosed
				}
				p.previewHandled = true
				p.done = true
				p.mu.Unlock()
				return StreamComplete, nil
			}
			return StreamNeedMoreInput, nil
		}
		br := newBitReader(csAvail)
		pfh, err := readFrameHeader(br, hdr, true)
		if err != nil {
			p.mu.Unlock()
			emitWarnings()
			if !eof && pushIsIncompleteErr(err) {
				return StreamNeedMoreInput, nil
			}
			if eof && opts.AllowPartialFiles {
				p.mu.Lock()
				if p.closed {
					p.mu.Unlock()
					return StreamNeedMoreInput, ErrClosed
				}
				p.previewHandled = true
				p.done = true
				p.mu.Unlock()
				return StreamComplete, nil
			}
			return StreamNeedMoreInput, err
		}
		prevHdr := *hdr
		prevHdr.width = hdr.preview.Width
		prevHdr.height = hdr.preview.Height
		if opts.StrictLevel {
			var prevInvis uint64
			if err := validateStrictFrameLevel(&prevHdr, pfh, p.st.strictLevel, &prevInvis); err != nil {
				p.mu.Unlock()
				emitWarnings()
				return StreamNeedMoreInput, err
			}
		}
		numG, numLFG, numSec, err := checkFrameLimits(opts.Limits, &prevHdr, pfh)
		if err != nil {
			p.mu.Unlock()
			emitWarnings()
			return StreamNeedMoreInput, err
		}
		ptoc, err := readFrameTOCExCtx(stepCtx, br, numSec, true, opts.Limits)
		if err != nil {
			p.mu.Unlock()
			emitWarnings()
			if !eof && pushIsIncompleteErr(err) {
				return StreamNeedMoreInput, nil
			}
			if eof && opts.AllowPartialFiles && canStopPartialOnErr(stepCtx, err) {
				p.mu.Lock()
				if p.closed {
					p.mu.Unlock()
					return StreamNeedMoreInput, ErrClosed
				}
				p.previewHandled = true
				p.done = true
				p.mu.Unlock()
				return StreamComplete, nil
			}
			return StreamNeedMoreInput, err
		}
		payOff := br.byteOffset()
		avail := len(csAvail) - payOff
		if uint64(avail) < ptoc.totalLen {
			if !eof {
				p.mu.Unlock()
				emitWarnings()
				return StreamNeedMoreInput, nil
			}
			if !opts.AllowPartialFiles {
				p.mu.Unlock()
				emitWarnings()
				return StreamNeedMoreInput, formatErr("toc", "preview frame payload truncated")
			}
		}
		takeLen := int(min(uint64(avail), ptoc.totalLen))
		var payload []byte
		if !opts.SkipPreview {
			payload = append([]byte(nil), csAvail[payOff:payOff+takeLen]...)
		}
		ext.csPos += payOff + takeLen
		ext.compactCS()
		p.previewHandled = true
		p.st.invisFrameIdx = 1
		p.mu.Unlock()
		emitWarnings()
		if !opts.SkipPreview {
			pfh.isLast = true
			pfh.normalFrame = true
			prevSt := decodeSessionState{invisFrameIdx: 1, strictLevel: p.st.strictLevel}
			prevOpts := opts
			prevOpts.AllowPartialFiles = eof && opts.AllowPartialFiles
			prev, derr := decodeSingleFrame(stepCtx, payload, pfh, ptoc, numG, numLFG, numSec, &prevHdr, &prevSt, prevOpts, nil, nil)
			if derr != nil {
				if cerr := checkClosed(); cerr != nil {
					return StreamNeedMoreInput, cerr
				}
				return StreamNeedMoreInput, derr
			}
			p.mu.Lock()
			if p.closed {
				p.mu.Unlock()
				return StreamNeedMoreInput, ErrClosed
			}
			p.preview = prev
			if p.raster == nil && prev != nil {
				p.raster = prev
			}
			p.mu.Unlock()
			return StreamPreview, nil
		}
	} else {
		p.mu.Unlock()
		emitWarnings()
	}
	outROI, rawROI, roiErr := resolveDecodeCrop(opts.Crop, hdr, opts)
	if roiErr != nil {
		return StreamNeedMoreInput, roiErr
	}
	isAnim := hdr.haveAnimation || opts.Uncoalesced
	for {
		if err := checkClosed(); err != nil {
			return StreamNeedMoreInput, err
		}
		p.mu.Lock()
		if p.closed {
			p.mu.Unlock()
			return StreamNeedMoreInput, ErrClosed
		}
		eof = p.eof
		emittedSnap := p.emittedFrames
		hasRasterSnap := p.raster != nil
		csAvail := ext.csBuf[ext.csPos:]
		inf := p.inFlight
		if inf == nil {
			if len(csAvail) == 0 {
				p.mu.Unlock()
				if eof {
					if !opts.AllowPartialFiles {
						if emittedSnap > 0 || hasRasterSnap {
							return StreamNeedMoreInput, formatErr("bitstream", "unexpected end of bitstream")
						}
						return StreamNeedMoreInput, formatErr("decoder", "codestream produced no visible frames")
					}
					if emittedSnap > 0 || hasRasterSnap {
						p.mu.Lock()
						if p.closed {
							p.mu.Unlock()
							return StreamNeedMoreInput, ErrClosed
						}
						p.done = true
						p.mu.Unlock()
						return StreamComplete, nil
					}
					return StreamNeedMoreInput, formatErr("decoder", "codestream produced no visible frames")
				}
				return StreamNeedMoreInput, nil
			}
			br := newBitReader(csAvail)
			fh, err := readFrameHeader(br, hdr, false)
			if err != nil {
				p.mu.Unlock()
				if !eof && pushIsIncompleteErr(err) {
					return StreamNeedMoreInput, nil
				}
				if eof && opts.AllowPartialFiles && emittedSnap > 0 && canStopPartialOnErr(stepCtx, err) {
					p.mu.Lock()
					if p.closed {
						p.mu.Unlock()
						return StreamNeedMoreInput, ErrClosed
					}
					p.done = true
					p.mu.Unlock()
					return StreamComplete, nil
				}
				return StreamNeedMoreInput, err
			}
			numG, numLFG, numSec, err := checkFrameLimits(opts.Limits, hdr, fh)
			if err != nil {
				p.mu.Unlock()
				return StreamNeedMoreInput, err
			}
			toc, err := readFrameTOCExCtx(stepCtx, br, numSec, true, opts.Limits)
			if err != nil {
				p.mu.Unlock()
				if !eof && pushIsIncompleteErr(err) {
					return StreamNeedMoreInput, nil
				}
				if eof && opts.AllowPartialFiles && emittedSnap > 0 && canStopPartialOnErr(stepCtx, err) {
					p.mu.Lock()
					if p.closed {
						p.mu.Unlock()
						return StreamNeedMoreInput, ErrClosed
					}
					p.done = true
					p.mu.Unlock()
					return StreamComplete, nil
				}
				return StreamNeedMoreInput, err
			}
			if opts.StrictLevel {
				invisPix := p.st.invisPixels
				if err := validateStrictFrameLevel(hdr, fh, p.st.strictLevel, &invisPix); err != nil {
					p.mu.Unlock()
					return StreamNeedMoreInput, err
				}
				p.st.invisPixels = invisPix
			}
			ext.csPos += br.byteOffset()
			ext.compactCS()
			csAvail = ext.csBuf[ext.csPos:]
			inf = &pushInFlightFrame{
				fh:          fh,
				toc:         toc,
				numGroups:   numG,
				numLFGroups: numLFG,
				numSections: numSec,
			}
			p.inFlight = inf
		}
		avail := len(csAvail)
		frameComplete := uint64(avail) >= inf.toc.totalLen
		if frameComplete || eof {
			if !frameComplete && !opts.AllowPartialFiles {
				p.mu.Unlock()
				return StreamNeedMoreInput, formatErr("bitstream", "unexpected end of bitstream")
			}
			takeLen := int(min(uint64(avail), inf.toc.totalLen))
			payload := append([]byte(nil), csAvail[:takeLen]...)
			ext.csPos += takeLen
			ext.compactCS()
			p.inFlight = nil
			p.mu.Unlock()
			fh := inf.fh
			decodeFH := fh
			partialTrunc := !frameComplete && eof && opts.AllowPartialFiles
			if partialTrunc && fh.normalFrame && !fh.isLast && fh.duration == 0 && emittedSnap == 0 {
				cp := *fh
				cp.isLast = true
				decodeFH = &cp
			}
			isNormVisible := decodeFH.normalFrame && (decodeFH.duration > 0 || decodeFH.isLast)
			if isNormVisible {
				p.st.visFrameIdx++
				p.st.invisFrameIdx = 0
			} else {
				p.st.invisFrameIdx++
			}
			frameROI := rawROI
			if !decodeFH.isLast || decodeFH.lfLevel > 0 {
				frameROI = nil
			}
			decOpts := opts
			decOpts.AllowPartialFiles = eof && opts.AllowPartialFiles
			var raster *Raster
			var derr error
			if inf.lfGlobalDone && !partialTrunc && frameROI == nil {
				raster, derr = finalizeInFlightFrame(stepCtx, inf, payload, decodeFH, hdr, &p.st, decOpts, outROI)
				if derr != nil && decOpts.AllowPartialFiles && canStopPartialOnErr(stepCtx, derr) {
					raster, derr = decodeSingleFrame(stepCtx, payload, decodeFH, inf.toc, inf.numGroups, inf.numLFGroups, inf.numSections, hdr, &p.st, decOpts, frameROI, outROI)
				}
			} else {
				raster, derr = decodeSingleFrame(stepCtx, payload, decodeFH, inf.toc, inf.numGroups, inf.numLFGroups, inf.numSections, hdr, &p.st, decOpts, frameROI, outROI)
			}
			inf.release()
			if derr != nil {
				if cerr := checkClosed(); cerr != nil {
					return StreamNeedMoreInput, cerr
				}
				if (partialTrunc || (eof && opts.AllowPartialFiles)) && emittedSnap > 0 && canStopPartialOnErr(stepCtx, derr) {
					p.mu.Lock()
					if p.closed {
						p.mu.Unlock()
						return StreamNeedMoreInput, ErrClosed
					}
					p.done = true
					p.mu.Unlock()
					return StreamComplete, nil
				}
				return StreamNeedMoreInput, derr
			}
			if fh.lfLevel > 0 {
				if !isAnim && opts.ProgressiveDetail != ProgressiveFrameOnly && p.st.lfFrames[fh.lfLevel-1] != nil {
					lfPreview := renderLFFramePreview(stepCtx, p.st.lfFrames[fh.lfLevel-1], hdr, opts, outROI)
					if lfPreview != nil {
						p.mu.Lock()
						if p.closed {
							p.mu.Unlock()
							return StreamNeedMoreInput, ErrClosed
						}
						p.raster = lfPreview
						p.mu.Unlock()
						return StreamProgressive, nil
					}
				}
				continue
			}
			shouldEmit := decodeFH.normalFrame && (opts.Uncoalesced || decodeFH.duration > 0 || decodeFH.isLast)
			if shouldEmit && raster != nil {
				fr := Frame{
					Raster:          raster,
					Image:           rasterToImage(raster, hdr, opts, false),
					Duration:        fh.duration,
					Timecode:        fh.timecode,
					Name:            fh.name,
					Blend:           fh.blendingInfo,
					ECBlend:         append([]BlendingInfo(nil), fh.ecBlendingInfo...),
					SaveAsReference: fh.saveAsReference,
					X0:              int(fh.x0),
					Y0:              int(fh.y0),
				}
				streamDone := fh.isLast || partialTrunc
				p.mu.Lock()
				if p.closed {
					p.mu.Unlock()
					return StreamNeedMoreInput, ErrClosed
				}
				p.curFrame = &fr
				p.raster = raster
				p.emittedFrames++
				if isAnim {
					if streamDone {
						p.allFramesEmitted = true
					}
					p.mu.Unlock()
					return StreamFrame, nil
				}
				if streamDone {
					if containerWaitMore() {
						p.allFramesEmitted = true
						p.mu.Unlock()
						return StreamNeedMoreInput, nil
					}
					p.done = true
					p.mu.Unlock()
					return StreamComplete, nil
				}
				p.mu.Unlock()
				continue
			}
			if fh.isLast || partialTrunc {
				p.mu.Lock()
				if p.closed {
					p.mu.Unlock()
					return StreamNeedMoreInput, ErrClosed
				}
				if containerWaitMore() {
					p.allFramesEmitted = true
					p.mu.Unlock()
					return StreamNeedMoreInput, nil
				}
				p.done = true
				p.mu.Unlock()
				return StreamComplete, nil
			}
			continue
		}
		payloadSnap := csAvail[:avail:avail]
		p.mu.Unlock()
		if isAnim || opts.ProgressiveDetail == ProgressiveFrameOnly || inf.fh.frameType == FrameLF || inf.fh.frameType == FrameReferenceOnly || inf.fh.frameType == FrameSkipProgressive || inf.numSections == 1 || (!inf.fh.isLast && inf.fh.duration == 0) {
			return StreamNeedMoreInput, nil
		}
		progRaster, progReady, perr := stepInFlightProgressive(stepCtx, inf, payloadSnap, hdr, &p.st, opts, outROI)
		if perr != nil {
			if cerr := checkClosed(); cerr != nil {
				return StreamNeedMoreInput, cerr
			}
			if pushIsIncompleteErr(perr) {
				return StreamNeedMoreInput, nil
			}
			return StreamNeedMoreInput, perr
		}
		if progReady && progRaster != nil {
			p.mu.Lock()
			if p.closed {
				p.mu.Unlock()
				return StreamNeedMoreInput, ErrClosed
			}
			p.raster = progRaster
			p.mu.Unlock()
			return StreamProgressive, nil
		}
		return StreamNeedMoreInput, nil
	}
}

// Info 返回当前已解析的图像与容器元信息副本，在StreamBasicInfo之前返回nil
// 返回: *Info 图像元信息指针（未就绪时为nil）
func (p *PushDecoder) Info() *Info {
	if p == nil {
		return nil
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.info == nil {
		return nil
	}
	cp := cloneInfo(*p.info)
	return &cp
}

// Config 返回当前已解析的标准库图像配置，在StreamBasicInfo之前返回false
// 返回: image.Config 图像尺寸与颜色模型配置, bool 是否已就绪
func (p *PushDecoder) Config() (image.Config, bool) {
	if p == nil {
		return image.Config{}, false
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed || p.hdr == nil {
		return image.Config{}, false
	}
	return configFromHeader(p.hdr, p.opts), true
}

// Preview 返回当前已解码的内嵌预览帧光栅图像，未就绪或无预览时返回nil
// 返回: *Raster 预览帧光栅图像
func (p *PushDecoder) Preview() *Raster {
	if p == nil {
		return nil
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.preview
}

// Frame 返回当前最新产出的完整动画帧或主图帧副本，未就绪时返回nil
// 返回: *Frame 最新解码帧指针
func (p *PushDecoder) Frame() *Frame {
	if p == nil {
		return nil
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.curFrame == nil {
		return nil
	}
	cp := *p.curFrame
	cp.ECBlend = append([]BlendingInfo(nil), p.curFrame.ECBlend...)
	return &cp
}

// Raster 返回当前最新解码得到的渐进草图或完整高精度光栅图像，未就绪时返回nil
// 返回: *Raster 最新光栅图像（未就绪时为nil）
func (p *PushDecoder) Raster() *Raster {
	if p == nil {
		return nil
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.raster
}

// Image 返回当前最新解码得到的渐进草图或完整标准库图像，未就绪时返回nil
// 返回: image.Image 最新标准库图像（未就绪时为nil）
func (p *PushDecoder) Image() image.Image {
	if p == nil {
		return nil
	}
	p.mu.Lock()
	r := p.raster
	hdr := p.hdr
	opts := p.opts
	p.mu.Unlock()
	if r == nil {
		return nil
	}
	return rasterToImage(r, hdr, opts, false)
}

// FlushInto 将当前最新渐进或完整光栅图像直接打包写入目标交错像素缓冲dst
// 入参: dst 目标交错像素缓冲
// 返回: error 未解码出图像、解码器已关闭或缓冲参数错误
func (p *PushDecoder) FlushInto(dst *PixelBuffer) error {
	if p == nil {
		return ErrClosed
	}
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return ErrClosed
	}
	r := p.raster
	p.mu.Unlock()
	if r == nil {
		return formatErr("stream", "no decoded frame available")
	}
	return r.PackTo(dst)
}

// Reset 重置PushDecoder内部缓冲与状态机以便复用同一实例解码新的输入流，亦可用于重新启用已关闭的解码器
func (p *PushDecoder) Reset() {
	if p == nil {
		return
	}
	p.mu.Lock()
	if p.closeCancel != nil {
		p.closeCancel()
	}
	p.mu.Unlock()
	p.stepMu.Lock()
	defer p.stepMu.Unlock()
	p.mu.Lock()
	defer p.mu.Unlock()
	cctx, cancel := context.WithCancel(context.Background())
	p.closeCtx = cctx
	p.closeCancel = cancel
	p.ext = newPushBoxExtractor()
	p.hdr = nil
	p.st = decodeSessionState{}
	p.inFlight.release()
	p.inFlight = nil
	p.eof = false
	p.closed = false
	p.infoSent = false
	p.previewHandled = false
	p.allFramesEmitted = false
	p.done = false
	p.info = nil
	p.preview = nil
	p.raster = nil
	p.curFrame = nil
	p.emittedFrames = 0
	p.lastMetaBoxes = 0
}

// Close 立即取消在途Step并关闭PushDecoder释放内部输入缓冲与解码缓存
// 返回: error 始终返回nil
func (p *PushDecoder) Close() error {
	if p == nil {
		return nil
	}
	p.mu.Lock()
	p.closed = true
	if p.closeCancel != nil {
		p.closeCancel()
	}
	p.info = nil
	p.preview = nil
	p.raster = nil
	p.curFrame = nil
	p.mu.Unlock()
	if p.stepMu.TryLock() {
		p.mu.Lock()
		if p.closed {
			p.ext = newPushBoxExtractor()
			p.hdr = nil
			p.st = decodeSessionState{}
			p.inFlight.release()
			p.inFlight = nil
		}
		p.mu.Unlock()
		p.stepMu.Unlock()
	}
	return nil
}

// AddFrame 向流式编码器推入下一帧并立即编码释放上一待定帧像素内存
// 入参: ctx 取消与超时控制Context, frame 待编码单帧数据、时序与混合配置
// 返回: error 编码器已关闭、通道布局不匹配、超限或编码写入错误
func (se *StreamEncoder) AddFrame(ctx context.Context, frame Frame) error {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return err
	}
	if se == nil {
		return ErrClosed
	}
	se.mu.Lock()
	defer se.mu.Unlock()
	if se.closed {
		return ErrClosed
	}
	if se.stickyErr != nil {
		return se.stickyErr
	}
	if frame.SaveAsReference > 3 {
		return formatErrf("encoder", "frame %d save_as_reference out of range", se.frameCount)
	}
	fo := mergeFrameEncodeOptions(se.opts, frame.Options)
	if err := validateEncodeOptions(fo); err != nil {
		return err
	}
	wantIntOnly := (fo.Lossless || fo.Modular || (fo.Quality >= 100 && fo.Distance == 0)) &&
		!fo.ModularXYB && fo.ChromaSubsampling == ChromaSubsamplingNone && !fo.PremultiplyAlpha && (!fo.DiscardInvisible || fo.Lossless)
	if se.initialized && se.hdr.xybEncoded {
		wantIntOnly = false
	}
	var r *Raster
	var err error
	if frame.Raster != nil {
		r = frame.Raster
	} else if frame.Image != nil {
		r, err = rasterFromImageMode(frame.Image, !wantIntOnly, wantIntOnly)
		if err != nil {
			return err
		}
	} else {
		return formatErrf("encoder", "frame %d has neither Raster nor Image", se.frameCount)
	}
	if err := validateRasterForEncode(r); err != nil {
		return err
	}
	if !wantIntOnly {
		r = ensureFloatPlanes(r)
	}
	if !se.initialized {
		r = prepareRasterForEncode(r, fo)
		if err := se.initHeader(ctx, r, frame, fo); err != nil {
			return se.fail(err)
		}
	} else {
		if !se.hdr.haveAnimation && (frame.Duration > 0 || frame.Timecode > 0) {
			return formatErr("encoder", "frame duration requires Info.HaveAnimation")
		}
		if !se.hdr.animation.HaveTimecodes && frame.Timecode > 0 {
			return formatErr("encoder", "frame timecode requires Info.Animation.HaveTimecodes")
		}
		if se.alphaIdx >= 0 && r.AlphaIndex() < 0 {
			r = insertOpaqueAlpha(r, se.alphaIdx, se.protoExtra[se.alphaIdx], se.hdr.bitDepth)
		}
		if r.ColorChannels != se.protoColorCh || len(r.ExtraChannels) != len(se.protoExtra) {
			return formatErrf("encoder", "frame %d channel layout mismatch", se.frameCount)
		}
		normBD := func(bd BitDepth) BitDepth {
			if bd.BitsPerSample == 0 && !bd.FloatSample {
				return BitDepth{BitsPerSample: 8}
			}
			return bd
		}
		if normBD(r.BitDepth) != normBD(se.protoBitDepth) {
			return formatErrf("encoder", "frame %d bit depth mismatch", se.frameCount)
		}
		for e, ec := range r.ExtraChannels {
			ec0 := se.protoExtra[e]
			if ec.Type != ec0.Type || ec.AlphaAssociated != ec0.AlphaAssociated || ec.DimShift != ec0.DimShift {
				return formatErrf("encoder", "frame %d extra channel %d metadata mismatch", se.frameCount, e)
			}
			if normBD(ec.BitDepth) != normBD(ec0.BitDepth) {
				return formatErrf("encoder", "frame %d extra channel %d bit depth mismatch", se.frameCount, e)
			}
		}
		r = prepareRasterForEncode(r, fo)
		if se.writtenLevel == 5 {
			upChk := resolveUpsampling(fo.Upsampling)
			effWChk, effHChk := uint64(r.Width), uint64(r.Height)
			if fo.AlreadyDownsampled && upChk > 1 {
				effWChk *= uint64(upChk)
				effHChk *= uint64(upChk)
			}
			frameUseModular := resolveFrameUseModular(r, fo, se.hdr, se.useModular)
			if streamFrameExceedsLevel5(effWChk, effHChk, frame.Name, frameUseModular, fo, se.hdr, frame.Duration) {
				return formatErr("encoder", "frame exceeds Level 5 stream header; set EncodeOptions.Level = 10 upfront")
			}
		}
	}
	up := resolveUpsampling(fo.Upsampling)
	effW, effH := r.Width, r.Height
	if fo.AlreadyDownsampled && up > 1 {
		effW *= int(up)
		effH *= int(up)
	}
	if err := checkLimitsPixels(se.opts.Limits, uint64(effW), uint64(effH)); err != nil {
		return err
	}
	if err := checkCanvasMemoryLimit(se.opts.Limits, uint64(r.Width), uint64(r.Height), uint64(r.ColorChannels+len(r.ExtraChannels)), "stream encoder frame"); err != nil {
		return err
	}
	haveCrop := frame.X0 != 0 || frame.Y0 != 0 || effW != se.canvasW || effH != se.canvasH
	numExtra := len(se.hdr.extraChannels)
	if len(frame.ECBlend) > numExtra {
		return formatErrf("encoder", "frame %d extra channel blend count exceeds extra channels", se.frameCount)
	}
	pickAutoSlot := func() (uint8, bool) {
		for _, s := range [3]uint8{1, 2, 3} {
			if !se.userSlot[s] {
				return s, true
			}
		}
		return 0, false
	}
	var pendingSaveRef uint8
	if se.pending != nil {
		pendingSaveRef = se.pending.saveRef
	}
	pendingSaved := se.savedSlot
	resolveBlend := func(bi BlendingInfo) (BlendingInfo, error) {
		if bi.Source > 3 {
			return bi, formatErrf("encoder", "frame %d blend source out of range", se.frameCount)
		}
		if (bi.Mode == BlendBlend || bi.Mode == BlendMulAdd) && numExtra > 0 {
			if int(bi.AlphaChannel) >= numExtra {
				return bi, formatErrf("encoder", "frame %d blend alpha channel out of range", se.frameCount)
			}
			if bi.AlphaChannel == 0 && se.hdr.extraChannels[0].Type != ExtraChannelAlpha {
				if se.alphaIdx < 0 {
					return bi, formatErrf("encoder", "frame %d blend requires an alpha channel", se.frameCount)
				}
				bi.AlphaChannel = uint32(se.alphaIdx)
			}
		}
		if (haveCrop || bi.Mode != BlendReplace) && se.pending != nil {
			autoSrc := false
			if bi.Source == 0 && se.pending.frame.Duration > 0 {
				if pendingSaveRef != 0 {
					bi.Source = pendingSaveRef
				} else {
					slot, ok := pickAutoSlot()
					if !ok {
						return bi, formatErrf("encoder", "frame %d has no available reference slot for automatic blending", se.frameCount)
					}
					bi.Source = slot
					autoSrc = true
				}
			}
			if bi.Source != 0 {
				if pendingSaveRef == 0 && (autoSrc || !pendingSaved[bi.Source]) {
					pendingSaveRef = bi.Source
					pendingSaved[bi.Source] = true
				} else if !pendingSaved[bi.Source] && pendingSaveRef != bi.Source {
					return bi, formatErrf("encoder", "frame %d blend source references unsaved slot %d", se.frameCount, bi.Source)
				}
			}
		}
		return bi, nil
	}
	blend, err := resolveBlend(frame.Blend)
	if err != nil {
		return err
	}
	var ecBlend []BlendingInfo
	if numExtra > 0 {
		ecBlend = make([]BlendingInfo, numExtra)
		for e := range numExtra {
			srcBi := blend
			if e < len(frame.ECBlend) {
				srcBi, err = resolveBlend(frame.ECBlend[e])
				if err != nil {
					return err
				}
			}
			ecBlend[e] = srcBi
		}
	}
	if se.pending != nil {
		se.pending.saveRef = pendingSaveRef
		se.savedSlot = pendingSaved
		if err := se.flushPending(ctx, false); err != nil {
			return se.fail(err)
		}
	}
	se.pending = &streamPendingFrame{
		frame:    frame,
		raster:   r,
		haveCrop: haveCrop,
		blend:    blend,
		ecBlend:  ecBlend,
		saveRef:  frame.SaveAsReference,
	}
	if frame.SaveAsReference > 0 {
		se.savedSlot[frame.SaveAsReference] = true
		se.userSlot[frame.SaveAsReference] = true
	}
	return nil
}

// Close 编码并写出最后一帧（isLast=true），并在容器尾部流式写出jxli帧索引盒与自定义扩展盒
// 返回: error 未推入任何帧或最终编码封装写入错误
func (se *StreamEncoder) Close() error {
	if se == nil {
		return nil
	}
	return se.CloseContext(context.Background())
}

// CloseContext 使用指定Context控制取消并编码写出最后一帧与容器尾盒
// 入参: ctx 用于取消与超时控制的Context
// 返回: error 取消、未推入任何帧或最终编码封装写入错误
func (se *StreamEncoder) CloseContext(ctx context.Context) error {
	ctx = normalizeContext(ctx)
	if se == nil {
		return nil
	}
	se.mu.Lock()
	defer se.mu.Unlock()
	if se.closed {
		return se.stickyErr
	}
	if se.stickyErr != nil {
		se.closed = true
		return se.stickyErr
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	se.closed = true
	if se.pending == nil {
		return se.fail(formatErr("encoder", "no frames added to stream encoder"))
	}
	se.pending.saveRef = 0
	if err := se.flushPending(ctx, true); err != nil {
		return se.fail(err)
	}
	if !se.needContainer {
		return nil
	}
	var tail []byte
	if se.opts.IncludeIndex && se.hdr.haveAnimation && len(se.idxEntries) > 0 {
		se.idxEntries[len(se.idxEntries)-1].duration = se.accDur
		se.idxEntries[len(se.idxEntries)-1].frameCount = se.accFrames
		entries := make([]FrameIndexEntry, len(se.idxEntries))
		var prevOff uint64
		for i, e := range se.idxEntries {
			entries[i] = FrameIndexEntry{
				OffsetDelta: e.offset - prevOff,
				Duration:    e.duration,
				FrameCount:  e.frameCount,
			}
			prevOff = e.offset
		}
		fi := &FrameIndex{
			TNum:    se.hdr.animation.TPSDenominator,
			TDen:    se.hdr.animation.TPSNumerator,
			Entries: entries,
		}
		idxPayload, err := encodeFrameIndex(fi)
		if err != nil {
			return se.fail(err)
		}
		tail = appendBox(tail, [4]byte{'j', 'x', 'l', 'i'}, idxPayload)
	}
	for _, b := range se.opts.ExtraBoxes {
		var err error
		tail, err = appendMaybeCompressedBox(tail, b.Type, b.Data, b.Compressed, se.opts.BrotliEffort)
		if err != nil {
			return se.fail(err)
		}
	}
	if len(tail) > 0 {
		if err := se.writeOut(tail); err != nil {
			return se.fail(err)
		}
	}
	return nil
}

// rawLen 返回当前待解析原始输入缓冲中的未读字节数
// 返回: int 未读字节长度
func (e *pushBoxExtractor) rawLen() int {
	return len(e.rawBuf) - e.rawPos
}

// rawAvail 返回当前待解析原始输入缓冲的未读字节切片视图
// 返回: []byte 未读字节切片
func (e *pushBoxExtractor) rawAvail() []byte {
	return e.rawBuf[e.rawPos:]
}

// consumeRaw 向前推进原始输入游标并在安全时机压缩或释放底层缓冲
// 入参: n 本次消费的字节数
func (e *pushBoxExtractor) consumeRaw(n int) {
	e.rawPos += n
	e.rawOffset += int64(n)
	if e.rawPos >= len(e.rawBuf) {
		if cap(e.rawBuf) > 65536 {
			e.rawBuf = nil
		} else {
			e.rawBuf = e.rawBuf[:0]
		}
		e.rawPos = 0
		return
	}
	if e.rawPos >= 65536 {
		rem := len(e.rawBuf) - e.rawPos
		copy(e.rawBuf[:rem], e.rawBuf[e.rawPos:])
		e.rawBuf = e.rawBuf[:rem]
		e.rawPos = 0
	}
}

// compactCS 在已消费码流前缀足够大或缓冲已清空且容量过大时回收旧帧底层切片内存
func (e *pushBoxExtractor) compactCS() {
	if e.csPos == 0 {
		return
	}
	if e.csPos >= len(e.csBuf) {
		if cap(e.csBuf) > 1<<20 {
			e.csBuf = nil
		} else {
			e.csBuf = e.csBuf[:0]
		}
		e.csPos = 0
		return
	}
	if e.csPos >= 65536 {
		rem := len(e.csBuf) - e.csPos
		copy(e.csBuf[:rem], e.csBuf[e.csPos:])
		e.csBuf = e.csBuf[:rem]
		e.csPos = 0
	}
}

// pumpCtx 在上下文取消与资源限制下将新喂入的原始输入字节增量拆包为码流与容器元数据
// 入参: ctx 用于取消控制的上下文, eof 输入是否已结束, opts 解码选项
// 返回: bool 签名及前导结构是否已就绪, error 取消、格式或资源超限错误
func (e *pushBoxExtractor) pumpCtx(ctx context.Context, eof bool, opts DecodeOptions) (bool, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return false, err
	}
	if e.format == FormatUnknown {
		raw := e.rawAvail()
		if len(raw) == 0 {
			if eof {
				return false, formatErr("stream", "empty input")
			}
			return false, nil
		}
		ready, err := pushCheckSignaturePrefix(raw, eof)
		if err != nil {
			return false, err
		}
		if !ready {
			return false, nil
		}
		if len(raw) >= len(jxlContainerSig) && string(raw[:len(jxlContainerSig)]) == string(jxlContainerSig) {
			e.format = FormatContainer
			e.pc.format = FormatContainer
			e.consumeRaw(len(jxlContainerSig))
			e.boxIdx = 1
		} else {
			e.format = FormatCodestream
			e.pc.format = FormatCodestream
		}
	}
	if e.format == FormatCodestream {
		if raw := e.rawAvail(); len(raw) > 0 {
			e.csBuf = append(e.csBuf, raw...)
			e.consumeRaw(len(raw))
		}
		return true, nil
	}
	flushPendingJxlp := func() {
		for e.jxlpPending != nil {
			part, ok := e.jxlpPending[e.nextJxlpIdx]
			if !ok {
				break
			}
			e.csBuf = append(e.csBuf, part...)
			e.jxlpMem -= uint64(len(part))
			delete(e.jxlpPending, e.nextJxlpIdx)
			e.nextJxlpIdx++
		}
	}
	for {
		if err := ctx.Err(); err != nil {
			return false, err
		}
		if e.inCSBox {
			raw := e.rawAvail()
			if len(raw) == 0 {
				if eof && !e.inCSUnbounded && e.inCSRem > 0 {
					if !opts.AllowPartialFiles {
						return false, formatErr("container", "box extends past end of file")
					}
					e.inCSBox = false
					e.inCSRem = 0
				}
				break
			}
			var take int
			if e.inCSUnbounded {
				take = len(raw)
			} else {
				take = int(min(uint64(len(raw)), e.inCSRem))
			}
			e.csBuf = append(e.csBuf, raw[:take]...)
			e.consumeRaw(take)
			if !e.inCSUnbounded {
				e.inCSRem -= uint64(take)
				if e.inCSRem == 0 {
					e.inCSBox = false
					flushPendingJxlp()
				}
			}
			continue
		}
		raw := e.rawAvail()
		if len(raw) < 8 {
			if eof && len(raw) > 0 && !opts.AllowPartialFiles {
				return false, formatErr("container", "truncated box header")
			}
			break
		}
		boxOff := e.rawOffset
		rawSize := binary.BigEndian.Uint32(raw[0:4])
		var boxType [4]byte
		copy(boxType[:], raw[4:8])
		hdrLen := uint64(8)
		var boxSize uint64
		unbounded := false
		if rawSize == 1 {
			if len(raw) < 16 {
				if eof && !opts.AllowPartialFiles {
					return false, formatErr("container", "truncated extended box size")
				}
				break
			}
			boxSize = binary.BigEndian.Uint64(raw[8:16])
			hdrLen = 16
			if boxSize < 16 {
				return false, formatErr("container", "invalid extended box size")
			}
		} else if rawSize == 0 {
			unbounded = true
		} else {
			if rawSize < 8 {
				return false, formatErr("container", "invalid box size")
			}
			boxSize = uint64(rawSize)
		}
		if e.boxIdx == 1 {
			if boxType != [4]byte{'f', 't', 'y', 'p'} {
				return false, formatErr("container", "second box must be ftyp")
			}
		} else if boxType == [4]byte{'J', 'X', 'L', ' '} || boxType == [4]byte{'f', 't', 'y', 'p'} {
			return false, formatErr("container", "duplicate signature or ftyp box")
		}
		isCodestreamBox := boxType == [4]byte{'j', 'x', 'l', 'c'} || boxType == [4]byte{'j', 'x', 'l', 'p'}
		if isCodestreamBox {
			if boxType == [4]byte{'j', 'x', 'l', 'c'} {
				if e.seenJxlp {
					return false, formatErr("container", "cannot mix jxlc and jxlp boxes")
				}
				if e.seenJxlc {
					return false, formatErr("container", "duplicate jxlc box")
				}
				e.seenJxlc = true
				e.seenCodestream = true
				e.consumeRaw(int(hdrLen))
				e.boxIdx++
				if unbounded {
					e.inCSBox = true
					e.inCSUnbounded = true
					e.inCSRem = 0
				} else {
					e.inCSBox = boxSize > hdrLen
					e.inCSUnbounded = false
					e.inCSRem = boxSize - hdrLen
				}
				continue
			}
			if e.seenJxlc {
				return false, formatErr("container", "cannot mix jxlc and jxlp boxes")
			}
			if e.minorVersion == 0 && e.seenJxlpEnd {
				return false, formatErr("container", "jxlp box after terminating jxlp")
			}
			if !unbounded && boxSize-hdrLen < 4 {
				return false, formatErr("container", "truncated jxlp index")
			}
			if uint64(len(raw)) < hdrLen+4 {
				if eof {
					return false, formatErr("container", "truncated jxlp index")
				}
				break
			}
			idxVal := binary.BigEndian.Uint32(raw[hdrLen : hdrLen+4])
			isLast := (idxVal & 0x80000000) != 0
			seqIdx := idxVal & 0x7fffffff
			if !isLast && seqIdx == 0x7fffffff {
				return false, formatErr("container", "jxlp index overflow")
			}
			if unbounded && !isLast && (e.minorVersion == 0 || !e.seenJxlpEnd) && !opts.AllowPartialFiles {
				return false, formatErr("container", "unbounded jxlp box must be terminating")
			}
			if e.minorVersion == 0 {
				if seqIdx != e.nextJxlpIdx {
					return false, formatErrf("container", "non-sequential jxlp index %d (want %d)", seqIdx, e.nextJxlpIdx)
				}
				e.nextJxlpIdx++
				e.seenJxlp = true
				e.seenCodestream = true
				if isLast {
					e.seenJxlpEnd = true
				}
				e.consumeRaw(int(hdrLen + 4))
				e.boxIdx++
				if unbounded {
					e.inCSBox = true
					e.inCSUnbounded = true
					e.inCSRem = 0
				} else {
					rem := boxSize - hdrLen - 4
					e.inCSBox = rem > 0
					e.inCSUnbounded = false
					e.inCSRem = rem
				}
				continue
			}
			if seqIdx < e.nextJxlpIdx {
				return false, formatErr("container", "duplicate jxlp index")
			}
			if e.jxlpPending != nil {
				if _, dup := e.jxlpPending[seqIdx]; dup {
					return false, formatErr("container", "duplicate jxlp index")
				}
			}
			if isLast {
				if e.seenJxlpEnd {
					return false, formatErr("container", "duplicate terminating jxlp box")
				}
			}
			if seqIdx == e.nextJxlpIdx {
				e.nextJxlpIdx++
				e.seenJxlp = true
				e.seenCodestream = true
				if isLast {
					e.seenJxlpEnd = true
					e.jxlpLastIdx = seqIdx
				}
				e.consumeRaw(int(hdrLen + 4))
				e.boxIdx++
				if unbounded {
					e.inCSBox = true
					e.inCSUnbounded = true
					e.inCSRem = 0
				} else {
					rem := boxSize - hdrLen - 4
					e.inCSBox = rem > 0
					e.inCSUnbounded = false
					e.inCSRem = rem
					if rem == 0 {
						flushPendingJxlp()
					}
				}
				continue
			}
			if unbounded && !eof {
				break
			}
			var partLen uint64
			if unbounded {
				partLen = uint64(len(raw)) - hdrLen - 4
			} else {
				partLen = boxSize - hdrLen - 4
				if uint64(len(raw)) < boxSize {
					if eof && !opts.AllowPartialFiles {
						return false, formatErr("container", "box extends past end of file")
					}
					break
				}
			}
			nextMem, carry := bits.Add64(e.usedMem+e.jxlpMem, partLen, 0)
			if carry != 0 {
				nextMem = math.MaxUint64
			}
			if err := checkLimitsMemory(opts.Limits, nextMem, "out-of-order jxlp buffer"); err != nil {
				return false, err
			}
			part := append([]byte(nil), raw[hdrLen+4:hdrLen+4+partLen]...)
			if e.jxlpPending == nil {
				e.jxlpPending = make(map[uint32][]byte)
			}
			e.jxlpPending[seqIdx] = part
			e.jxlpMem += partLen
			e.seenJxlp = true
			e.seenCodestream = true
			if isLast {
				e.seenJxlpEnd = true
				e.jxlpLastIdx = seqIdx
			}
			e.consumeRaw(int(hdrLen + 4 + partLen))
			e.boxIdx++
			flushPendingJxlp()
			continue
		}
		if unbounded && !eof {
			break
		}
		var payloadLen uint64
		if unbounded {
			payloadLen = uint64(len(raw)) - hdrLen
		} else {
			payloadLen = boxSize - hdrLen
			if uint64(len(raw)) < boxSize {
				if eof && !opts.AllowPartialFiles {
					return false, formatErr("container", "box extends past end of file")
				}
				break
			}
		}
		payload := append([]byte(nil), raw[hdrLen:hdrLen+payloadLen]...)
		consumed := hdrLen + payloadLen
		e.consumeRaw(int(consumed))
		if err := e.consumeMetaBoxCtx(ctx, boxType, payload, boxOff, unbounded, opts); err != nil {
			return false, err
		}
		e.boxIdx++
	}
	if eof && e.format == FormatContainer && !opts.AllowPartialFiles {
		if !e.seenFtyp {
			return false, formatErr("container", "missing ftyp box")
		}
		if !e.seenCodestream {
			return false, formatErr("container", "container missing codestream box")
		}
		if e.seenJxlp && !e.seenJxlpEnd {
			return false, formatErr("container", "missing terminating jxlp box")
		}
		if e.seenJxlp && e.minorVersion != 0 && (len(e.jxlpPending) > 0 || e.nextJxlpIdx != e.jxlpLastIdx+1) {
			return false, formatErr("container", "non-contiguous jxlp indices")
		}
	}
	return true, nil
}

// consumeMetaBoxCtx 在上下文取消与资源限制下解析完整到达的非码流容器盒并挂载到增量parsedContainer结构中
// 入参: ctx 用于取消控制的上下文, boxType 4字节盒类型, payload 盒载荷切片, boxOff 盒起始字节偏移, unbounded 盒头是否声明为无界盒, opts 解码选项
// 返回: error 取消、盒格式或限额错误
func (e *pushBoxExtractor) consumeMetaBoxCtx(ctx context.Context, boxType [4]byte, payload []byte, boxOff int64, unbounded bool, opts DecodeOptions) error {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return err
	}
	if boxType == [4]byte{'f', 't', 'y', 'p'} {
		if len(payload) < 12 || len(payload)%4 != 0 {
			return formatErr("container", "truncated ftyp box")
		}
		if string(payload[0:4]) != "jxl " {
			return formatErr("container", "invalid ftyp major brand")
		}
		minorVer := binary.BigEndian.Uint32(payload[4:8])
		if minorVer > 1 {
			return unsupportedErr("container", "unsupported ftyp minor version")
		}
		hasCompat := false
		for j := 8; j+4 <= len(payload); j += 4 {
			if string(payload[j:j+4]) == "jxl " {
				hasCompat = true
				break
			}
		}
		if !hasCompat {
			return formatErr("container", "ftyp missing jxl compatible brand")
		}
		e.minorVersion = minorVer
		e.seenFtyp = true
		return nil
	}
	if boxType == [4]byte{'j', 'x', 'l', 'l'} {
		if e.boxIdx != 2 || unbounded || !e.seenFtyp || e.seenCodestream || e.seenJxll {
			return formatErr("container", "jxll box misplaced or duplicated")
		}
		if len(payload) != 1 {
			return formatErr("container", "truncated jxll box")
		}
		if payload[0] != 5 && payload[0] != 10 {
			return unsupportedErr("container", "unsupported jxll level")
		}
		e.pc.level = payload[0]
		e.seenJxll = true
		e.pc.boxes = append(e.pc.boxes, Box{Type: boxType, Data: payload})
		e.pc.boxOffsets = append(e.pc.boxOffsets, boxOff)
		return nil
	}
	effType := boxType
	effData := payload
	compressed := false
	remLimits := func(msg string) (Limits, error) {
		eff := normalizeLimits(opts.Limits)
		remLim := eff
		if limitActive(eff.MaxMemoryBytes) {
			if e.usedMem >= eff.MaxMemoryBytes {
				req, carry := bits.Add64(e.usedMem, 1, 0)
				if carry != 0 {
					req = math.MaxUint64
				}
				return remLim, limitErr("memory", eff.MaxMemoryBytes, req, msg)
			}
			remLim.MaxMemoryBytes = eff.MaxMemoryBytes - e.usedMem
		}
		return remLim, nil
	}
	addUsedMem := func(n uint64, msg string) error {
		nextMem, carry := bits.Add64(e.usedMem, n, 0)
		if carry != 0 {
			nextMem = math.MaxUint64
		}
		if err := checkLimitsMemory(opts.Limits, nextMem, msg); err != nil {
			return err
		}
		e.usedMem = nextMem
		return nil
	}
	if boxType == [4]byte{'b', 'r', 'o', 'b'} {
		if len(payload) < 4 {
			return formatErr("container", "truncated brob box")
		}
		copy(effType[:], payload[0:4])
		if isForbiddenBrobType(effType) {
			return formatErr("container", "invalid compressed box type in brob")
		}
		remLim, err := remLimits("brob decompressed box exceeds memory limit")
		if err != nil {
			return err
		}
		dec, err := brotliDecompressCtx(ctx, payload[4:], remLim)
		if err != nil {
			return err
		}
		effData = dec
		compressed = true
	}
	if err := addUsedMem(uint64(len(effData)), "container metadata boxes"); err != nil {
		return err
	}
	e.pc.boxes = append(e.pc.boxes, Box{Type: effType, Compressed: compressed, Data: effData})
	e.pc.boxOffsets = append(e.pc.boxOffsets, boxOff)
	switch effType {
	case [4]byte{'E', 'x', 'i', 'f'}:
		if len(effData) < 4 {
			return formatErr("container", "truncated Exif box")
		}
		tiffOff := binary.BigEndian.Uint32(effData[:4])
		if uint64(tiffOff) > uint64(len(effData)-4) {
			return formatErr("container", "Exif tiff_header_offset exceeds payload")
		}
		if len(e.pc.exifs) == 0 {
			e.pc.exifTIFFOffset = tiffOff
			e.pc.exif = effData[4:]
		}
		e.pc.exifs = append(e.pc.exifs, effData[4:])
		e.pc.exifOffsets = append(e.pc.exifOffsets, tiffOff)
	case [4]byte{'x', 'm', 'l', ' '}:
		e.pc.xml = append(e.pc.xml, effData)
	case [4]byte{'j', 'u', 'm', 'b'}:
		e.pc.jumbf = append(e.pc.jumbf, effData)
	case [4]byte{'j', 'x', 'l', 'i'}:
		if e.seenJxli {
			return formatErr("container", "duplicate jxli box")
		}
		e.seenJxli = true
		remLim, err := remLimits("jxli frame index exceeds memory limit")
		if err != nil {
			return err
		}
		fi, err := parseFrameIndex(effData, remLim)
		if err != nil {
			return err
		}
		if err := addUsedMem(uint64(len(fi.Entries))*24, "jxli frame index exceeds memory limit"); err != nil {
			return err
		}
		e.pc.frameIndex = fi
	case [4]byte{'j', 'h', 'g', 'm'}:
		if e.pc.gainMap != nil {
			return formatErr("container", "duplicate jhgm box")
		}
		remLim, err := remLimits("jhgm gain map exceeds memory limit")
		if err != nil {
			return err
		}
		gm, err := parseGainMapCtx(ctx, effData, remLim)
		if err != nil {
			return err
		}
		if err := addUsedMem(uint64(len(gm.Metadata))+uint64(len(gm.AltICC))+uint64(len(gm.Codestream)), "jhgm gain map exceeds memory limit"); err != nil {
			return err
		}
		e.pc.gainMap = gm
	case [4]byte{'j', 'b', 'r', 'd'}:
		if len(e.pc.jbrd) > 0 {
			return formatErr("container", "duplicate jbrd box")
		}
		e.pc.jbrd = effData
	default:
		if opts.Warning != nil {
			e.pendingWarnings = append(e.pendingWarnings, Diagnostic{Offset: boxOff, Message: "unrecognized container box: " + string(effType[:])})
		}
	}
	return nil
}

// initHeader 根据首帧已预处理光栅与动画元信息初始化StreamEncoder的码流头、流式容器头与预览帧
// 入参: ctx 取消与超时控制Context, r 已按首帧选项预处理后的光栅图像, firstFrame 首帧配置, fo 首帧生效编码选项
// 返回: error 限制校验、码流头构建或写入错误
func (se *StreamEncoder) initHeader(ctx context.Context, r *Raster, firstFrame Frame, fo EncodeOptions) error {
	up := resolveUpsampling(fo.Upsampling)
	canvasW, canvasH := se.info.Width, se.info.Height
	if canvasW <= 0 || canvasH <= 0 {
		canvasW, canvasH = r.Width, r.Height
		if fo.AlreadyDownsampled && up > 1 {
			canvasW *= int(up)
			canvasH *= int(up)
		}
	}
	if err := checkLimitsPixels(se.opts.Limits, uint64(canvasW), uint64(canvasH)); err != nil {
		return err
	}
	totalCh := uint64(r.ColorChannels + len(r.ExtraChannels))
	if err := checkCanvasMemoryLimit(se.opts.Limits, uint64(canvasW), uint64(canvasH), totalCh, "stream encoder canvas"); err != nil {
		return err
	}
	se.canvasW = canvasW
	se.canvasH = canvasH
	se.protoColorCh = r.ColorChannels
	se.protoBitDepth = r.BitDepth
	se.protoExtra = append([]ExtraChannelInfo(nil), r.ExtraChannels...)
	se.alphaIdx = r.AlphaIndex()
	se.useModular = shouldUseModular(r, fo)
	se.useXYB = shouldUseXYB(r, fo, se.useModular)
	hdr := buildCodestreamHeaderFromRaster(r, fo, se.useXYB)
	hdr.width = uint32(canvasW)
	hdr.height = uint32(canvasH)
	if se.info.HaveAnimation || se.info.Animation != (AnimationHeader{}) || firstFrame.Duration > 0 || firstFrame.Timecode > 0 {
		hdr.haveAnimation = true
		hdr.animation = se.info.Animation
		if firstFrame.Timecode > 0 {
			hdr.animation.HaveTimecodes = true
		}
		if hdr.animation.TPSNumerator == 0 {
			hdr.animation.TPSNumerator = 100
		}
		if hdr.animation.TPSDenominator == 0 {
			hdr.animation.TPSDenominator = 1
		}
	}
	level, err := resolveCodestreamLevel(hdr, se.opts.Level)
	if err != nil {
		return err
	}
	firstMod := resolveFrameUseModular(r, fo, hdr, se.useModular)
	firstUp := resolveUpsampling(fo.Upsampling)
	firstEffW, firstEffH := uint64(r.Width), uint64(r.Height)
	if fo.AlreadyDownsampled && firstUp > 1 {
		firstEffW *= uint64(firstUp)
		firstEffH *= uint64(firstUp)
	}
	firstExceedsL5 := streamFrameExceedsLevel5(firstEffW, firstEffH, firstFrame.Name, firstMod, fo, hdr, firstFrame.Duration)
	if firstExceedsL5 {
		if se.opts.Level == 5 {
			return formatErr("encoder", "codestream frame options exceed Level 5 limits")
		}
		if se.opts.Level == 0 && level == 5 {
			level = 10
		}
	}
	se.writtenLevel = level
	se.hdr = hdr
	se.needContainer = se.opts.Format == FormatContainer ||
		len(se.opts.Exif) > 0 ||
		len(se.opts.Exifs) > 0 ||
		len(se.opts.XML) > 0 ||
		len(se.opts.JUMBF) > 0 ||
		(se.opts.IncludeIndex && hdr.haveAnimation) ||
		se.opts.GainMap != nil ||
		len(se.opts.ExtraBoxes) > 0 ||
		se.opts.PartialCodestreamSize > 0 ||
		(level != 5 && se.opts.Format != FormatCodestream)
	if se.needContainer {
		prefix, err := buildStreamContainerPrefix(level, se.opts)
		if err != nil {
			return err
		}
		if err := se.writeOut(prefix); err != nil {
			return err
		}
	}
	bw := newBitWriter(256)
	if err := writeCodestreamHeader(bw, hdr); err != nil {
		return err
	}
	if hdr.havePreview && se.opts.Preview != nil {
		if err := writePreviewFrame(ctx, bw, se.opts.Preview, hdr, se.useModular, se.opts); err != nil {
			return err
		}
	}
	if err := se.writeRawChunk(bw.bytes(), false); err != nil {
		return err
	}
	se.initialized = true
	return nil
}

// flushPending 将当前单帧前瞻缓冲中的待定帧编码为字节块写出并释放其像素内存
// 入参: ctx 取消与超时控制Context, isLast 当前帧是否为动画末帧
// 返回: error 编码或写入错误
func (se *StreamEncoder) flushPending(ctx context.Context, isLast bool) error {
	p := se.pending
	se.pending = nil
	frameOffset := se.writtenBytes
	fo := mergeFrameEncodeOptions(se.opts, p.frame.Options)
	frameUseModular := resolveFrameUseModular(p.raster, fo, se.hdr, se.useModular)
	up := resolveUpsampling(fo.Upsampling)
	effW, effH := uint64(p.raster.Width), uint64(p.raster.Height)
	if fo.AlreadyDownsampled && up > 1 {
		effW *= uint64(up)
		effH *= uint64(up)
	}
	hiPix, framePix := bits.Mul64(effW, effH)
	frameExceedsL5 := hiPix != 0 || streamFrameExceedsLevel5(effW, effH, p.frame.Name, frameUseModular, fo, se.hdr, p.frame.Duration)
	if p.frame.Duration == 0 && !isLast {
		nextInvis, carry := bits.Add64(se.invisPixels, framePix, 0)
		if carry != 0 || nextInvis > 1<<28 {
			frameExceedsL5 = true
		} else {
			se.invisPixels = nextInvis
		}
	} else {
		se.invisPixels = 0
	}
	if frameExceedsL5 && se.writtenLevel == 5 {
		return formatErr("encoder", "frame exceeds Level 5 stream header; set EncodeOptions.Level = 10 upfront")
	}
	fh := buildFrameHeaderForRaster(p.raster, se.hdr, fo, frameUseModular, isLast, p.frame.Duration, p.frame.Timecode, p.frame.Name, p.blend, p.haveCrop, int32(p.frame.X0), int32(p.frame.Y0), p.saveRef)
	if len(p.ecBlend) > 0 {
		fh.ecBlendingInfo = p.ecBlend
	}
	patchSlot := uint8(0)
	if len(fo.Patches) > 0 {
		var busy [4]bool
		if p.haveCrop || p.blend.Mode != BlendReplace {
			busy[p.blend.Source] = true
		}
		for _, eb := range p.ecBlend {
			if p.haveCrop || eb.Mode != BlendReplace {
				busy[eb.Source] = true
			}
		}
		for s := range 4 {
			if se.savedSlot[s] {
				busy[s] = true
			}
		}
		if busy[0] {
			foundSlot := false
			for _, cand := range [3]uint8{3, 2, 1} {
				if !busy[cand] {
					patchSlot = cand
					foundSlot = true
					break
				}
			}
			if !foundSlot {
				return formatErr("encoder", "no free reference slot available for patches")
			}
		}
	}
	atlas, feat, err := buildFeaturesForMainFrame(fo, se.hdr, fh, patchSlot)
	if err != nil {
		return err
	}
	fbw := newBitWriter(256)
	if atlas != nil {
		if err := writePatchRefFrame(ctx, fbw, atlas, se.hdr, frameUseModular, fo, patchSlot); err != nil {
			return err
		}
	}
	if frameUseModular {
		chans, mcfg := buildModularChannelsAndConfig(p.raster, se.hdr, fh, fo)
		sections, err := encodeModularFrameSections(ctx, chans, mcfg, fh, se.hdr, feat, fo.Workers)
		if err != nil {
			return err
		}
		if err := writeFrameWithSections(fbw, fh, se.hdr, sections, fo.CenterFirst, fo.CenterPoint); err != nil {
			return err
		}
	} else {
		if err := encodeVarDCTFrameWithOptionalLF(ctx, fbw, p.raster, se.hdr, fh, fo, feat); err != nil {
			return err
		}
	}
	if err := se.writeRawChunk(fbw.bytes(), isLast); err != nil {
		return err
	}
	if fh.canReference {
		se.savedSlot[fh.saveAsReference] = true
	}
	if se.opts.IncludeIndex && se.hdr.haveAnimation {
		isVisible := p.frame.Duration > 0 || isLast
		var needMask uint8
		if p.haveCrop || p.blend.Mode != BlendReplace {
			needMask |= 1 << p.blend.Source
		}
		for _, eb := range p.ecBlend {
			if p.haveCrop || eb.Mode != BlendReplace {
				needMask |= 1 << eb.Source
			}
		}
		if needMask != 0 && len(se.idxEntries) > 1 {
			keep := len(se.idxEntries)
			for keep > 1 && (needMask & ^se.idxEntries[keep-1].writtenMask) != 0 {
				se.accDur += se.idxEntries[keep-2].duration
				se.accFrames += se.idxEntries[keep-2].frameCount
				se.idxEntries[keep-2].duration = 0
				se.idxEntries[keep-2].frameCount = 0
				se.idxEntries[keep-2].writtenMask |= se.idxEntries[keep-1].writtenMask
				keep--
			}
			se.idxEntries = se.idxEntries[:keep]
		}
		isSelfContained := !p.haveCrop && p.blend.Mode == BlendReplace &&
			len(fo.Patches) == 0 && !fo.UseLFFrame && fo.ProgressiveDC == 0
		if isSelfContained {
			for _, eb := range p.ecBlend {
				if eb.Mode != BlendReplace {
					isSelfContained = false
					break
				}
			}
		}
		if se.frameCount == 0 || (isVisible && isSelfContained && se.accFrames > 0) {
			if len(se.idxEntries) > 0 {
				se.idxEntries[len(se.idxEntries)-1].duration = se.accDur
				se.idxEntries[len(se.idxEntries)-1].frameCount = se.accFrames
			}
			se.idxEntries = append(se.idxEntries, streamIndexEntry{offset: frameOffset})
			se.accDur = 0
			se.accFrames = 0
		}
		if fh.canReference {
			bit := uint8(1 << fh.saveAsReference)
			for i := range se.idxEntries {
				se.idxEntries[i].writtenMask |= bit
			}
		}
		if isVisible {
			se.accDur += uint64(p.frame.Duration)
			se.accFrames++
		}
	}
	se.frameCount++
	return nil
}

// writeRawChunk 按输出模式将已字节对齐的码流片段封装为流式jxlp盒或直写目标写入器
// 入参: chunk 已对齐的码流字节片段, isLast 当前片段是否为整个码流的最后一个jxlp分片
// 返回: error 底层写入错误
func (se *StreamEncoder) writeRawChunk(chunk []byte, isLast bool) error {
	if len(chunk) == 0 && !(se.needContainer && isLast) {
		return nil
	}
	if se.needContainer {
		partSz := se.opts.PartialCodestreamSize
		if partSz <= 0 {
			partSz = len(chunk)
		}
		for pos := 0; pos < len(chunk) || (len(chunk) == 0 && pos == 0); {
			end := min(pos+partSz, len(chunk))
			sub := chunk[pos:end]
			pos = end
			idx := se.jxlpIdx
			if idx > 0x7fffffff || (!(isLast && pos >= len(chunk)) && idx == 0x7fffffff) {
				return formatErr("container", "jxlp index overflow")
			}
			if isLast && pos >= len(chunk) {
				idx |= 0x80000000
			}
			se.jxlpIdx++
			payload := make([]byte, 4+len(sub))
			binary.BigEndian.PutUint32(payload[:4], idx)
			copy(payload[4:], sub)
			box := appendBox(nil, [4]byte{'j', 'x', 'l', 'p'}, payload)
			if err := se.writeOut(box); err != nil {
				return err
			}
			if len(chunk) == 0 {
				break
			}
		}
	} else {
		if err := se.writeOut(chunk); err != nil {
			return err
		}
	}
	se.writtenBytes += uint64(len(chunk))
	return nil
}

// writeOut 检查MaxOutputBytes输出预算上限并将字节片段写入底层写入器
// 入参: data 待写入的编码输出字节片段
// 返回: error 超出输出体积预算或底层写入失败时返回错误
func (se *StreamEncoder) writeOut(data []byte) error {
	if len(data) == 0 {
		return nil
	}
	next, carry := bits.Add64(se.emittedBytes, uint64(len(data)), 0)
	if se.opts.MaxOutputBytes > 0 && (carry != 0 || next > se.opts.MaxOutputBytes) {
		actual := next
		if carry != 0 {
			actual = math.MaxUint64
		}
		return limitErr("output", se.opts.MaxOutputBytes, actual, "encoded output exceeds MaxOutputBytes")
	}
	if _, err := se.w.Write(data); err != nil {
		return err
	}
	se.emittedBytes = next
	return nil
}

// release 归还在途帧持有的VarDCT高频熵解码器与全局决策树对象池缓冲
func (inf *pushInFlightFrame) release() {
	if inf == nil {
		return
	}
	if inf.vd != nil {
		inf.vd.release()
		inf.vd = nil
	}
	if inf.globalTree != nil {
		inf.globalTree.release()
		inf.globalTree = nil
	}
}

// fail 记录首个不可恢复的编码或写入错误为粘滞错误以阻断后续操作产生损坏码流
// 入参: err 发生的错误
// 返回: error 记录的粘滞错误
func (se *StreamEncoder) fail(err error) error {
	if err != nil && se.stickyErr == nil {
		se.stickyErr = err
	}
	return se.stickyErr
}
