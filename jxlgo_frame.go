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
	"math"
	"math/bits"
	"unicode/utf8"
)

// maxTOCSections 定义ISO/IEC 18181-1帧TOC允许的最大分段数上限
const maxTOCSections = 65536

// frameHeader 保存解码后的JXL帧头全部控制字段与派生状态标志
type frameHeader struct {
	frameType       FrameType
	encoding        Encoding
	flags           FrameFlags
	doYCbCr         bool
	jpegUpsampling  [3]uint8
	upsampling      uint32
	ecUpsampling    []uint32
	groupSizeShift  uint8
	xQMScale        uint8
	bQMScale        uint8
	passes          PassesInfo
	lfLevel         uint8
	haveCrop        bool
	x0              int32
	y0              int32
	width           uint32
	height          uint32
	blendingInfo    BlendingInfo
	ecBlendingInfo  []BlendingInfo
	duration        uint32
	timecode        uint32
	isLast          bool
	saveAsReference uint8
	saveBeforeCT    bool
	name            string
	restoration     RestorationFilter
	normalFrame     bool
	fullFrame       bool
	resetsCanvas    bool
	canReference    bool
}

// frameTOC 保存帧目录中各分段字节大小、偏移及总长度
type frameTOC struct {
	sizes    []uint32
	offsets  []uint64
	totalLen uint64
}

// defaultRestorationFilter 返回ISO/IEC 18181-1 Table F.12规定的默认恢复滤波器参数
// 返回: RestorationFilter 默认恢复滤波器配置
func defaultRestorationFilter() RestorationFilter {
	return RestorationFilter{
		Gaborish: true,
		GabWeights: [3][2]float32{
			{0.115169525, 0.061248592},
			{0.115169525, 0.061248592},
			{0.115169525, 0.061248592},
		},
		EPFIters: 2,
		EPFSharpLUT: [8]float32{
			0, 1.0 / 7.0, 2.0 / 7.0, 3.0 / 7.0, 4.0 / 7.0, 5.0 / 7.0, 6.0 / 7.0, 1.0,
		},
		EPFChannelScale: [3]float32{40.0, 5.0, 3.5},
		EPFQuantMul:     0.46,
		EPFPass0Scale:   0.9,
		EPFPass2Scale:   6.5,
		EPFBorderSADMul: 2.0 / 3.0,
		EPFSigmaModular: 1.0,
	}
}

// readRestorationFilter 从位流解析帧头中的Gaborish与边缘保持滤波器配置
// 入参: br 位流读取器, encoding 帧编码模式
// 返回: RestorationFilter 解析得到的恢复滤波器配置, error 位流读取或格式错误
func readRestorationFilter(br *bitReader, encoding Encoding) (RestorationFilter, error) {
	rf := defaultRestorationFilter()
	allDefault, err := br.readBool()
	if err != nil {
		return rf, err
	}
	if allDefault {
		return rf, nil
	}
	rf.Gaborish, err = br.readBool()
	if err != nil {
		return rf, err
	}
	if rf.Gaborish {
		rf.GabCustom, err = br.readBool()
		if err != nil {
			return rf, err
		}
		if rf.GabCustom {
			for c := range 3 {
				rf.GabWeights[c][0], err = br.readF16()
				if err != nil {
					return rf, err
				}
				rf.GabWeights[c][1], err = br.readF16()
				if err != nil {
					return rf, err
				}
				if math.Abs(1.0+4.0*float64(rf.GabWeights[c][0])+4.0*float64(rf.GabWeights[c][1])) < 1e-8 {
					return rf, formatErr("frame", "degenerate gaborish weights")
				}
			}
		}
	}
	epfIters, err := br.readBits(2)
	if err != nil {
		return rf, err
	}
	rf.EPFIters = uint8(epfIters)
	if rf.EPFIters > 0 {
		if encoding == EncodingVarDCT {
			rf.EPFSharpCustom, err = br.readBool()
			if err != nil {
				return rf, err
			}
			if rf.EPFSharpCustom {
				for i := range 8 {
					rf.EPFSharpLUT[i], err = br.readF16()
					if err != nil {
						return rf, err
					}
				}
			}
		}
		rf.EPFWeightCustom, err = br.readBool()
		if err != nil {
			return rf, err
		}
		if rf.EPFWeightCustom {
			for i := range 3 {
				rf.EPFChannelScale[i], err = br.readF16()
				if err != nil {
					return rf, err
				}
			}
			if _, err := br.readF16(); err != nil {
				return rf, err
			}
			if _, err := br.readF16(); err != nil {
				return rf, err
			}
		}
		rf.EPFSigmaCustom, err = br.readBool()
		if err != nil {
			return rf, err
		}
		if rf.EPFSigmaCustom {
			if encoding == EncodingVarDCT {
				rf.EPFQuantMul, err = br.readF16()
				if err != nil {
					return rf, err
				}
			}
			rf.EPFPass0Scale, err = br.readF16()
			if err != nil {
				return rf, err
			}
			rf.EPFPass2Scale, err = br.readF16()
			if err != nil {
				return rf, err
			}
			rf.EPFBorderSADMul, err = br.readF16()
			if err != nil {
				return rf, err
			}
		}
		if encoding == EncodingModular {
			rf.EPFSigmaModular, err = br.readF16()
			if err != nil {
				return rf, err
			}
			if rf.EPFSigmaModular < 1e-8 {
				return rf, formatErr("frame", "EPF modular sigma too small")
			}
		}
	}
	if err := readExtensions(br); err != nil {
		return rf, err
	}
	return rf, nil
}

// readBlendingInfo 从位流解析主通道或扩展通道的帧混合配置
// 入参: br 位流读取器, numExtra 扩展通道数量, fullFrame 当前帧是否覆盖整个画布
// 返回: BlendingInfo 解析得到的混合配置, error 位流读取或格式错误
func readBlendingInfo(br *bitReader, numExtra int, fullFrame bool) (BlendingInfo, error) {
	var bi BlendingInfo
	mode, err := br.readU32(0, 0, 1, 0, 2, 0, 3, 2)
	if err != nil {
		return bi, err
	}
	if mode > 4 {
		return bi, formatErrf("frame", "invalid blend mode %d", mode)
	}
	bi.Mode = BlendMode(mode)
	extra := numExtra > 0
	if extra && (bi.Mode == BlendBlend || bi.Mode == BlendMulAdd) {
		bi.AlphaChannel, err = br.readU32(0, 0, 1, 0, 2, 0, 3, 3)
		if err != nil {
			return bi, err
		}
		if int(bi.AlphaChannel) >= numExtra {
			return bi, formatErr("frame", "blend alpha channel out of range")
		}
	}
	if (extra && (bi.Mode == BlendBlend || bi.Mode == BlendMulAdd)) || bi.Mode == BlendMul {
		bi.Clamp, err = br.readBool()
		if err != nil {
			return bi, err
		}
	}
	if !fullFrame || bi.Mode != BlendReplace {
		src, err := br.readBits(2)
		if err != nil {
			return bi, err
		}
		bi.Source = uint8(src)
	}
	return bi, nil
}

// readPassesInfo 从位流解析渐进编码的Pass数量、位移及下采样配置
// 入参: br 位流读取器
// 返回: PassesInfo 解析得到的Pass配置, error 位流读取或格式错误
func readPassesInfo(br *bitReader) (PassesInfo, error) {
	p := PassesInfo{NumPasses: 1}
	np, err := br.readU32(1, 0, 2, 0, 3, 0, 4, 3)
	if err != nil {
		return p, err
	}
	p.NumPasses = np
	if np == 1 {
		return p, nil
	}
	p.NumDS, err = br.readU32(0, 0, 1, 0, 2, 0, 3, 1)
	if err != nil {
		return p, err
	}
	if p.NumDS > p.NumPasses {
		return p, formatErr("frame", "num_ds > num_passes")
	}
	p.Shift = make([]uint8, p.NumPasses)
	for i := range p.NumPasses - 1 {
		s, err := br.readBits(2)
		if err != nil {
			return p, err
		}
		p.Shift[i] = uint8(s)
	}
	if p.NumDS > 0 {
		p.Downsample = make([]uint32, p.NumDS)
		for i := range p.NumDS {
			p.Downsample[i], err = br.readU32(1, 0, 2, 0, 4, 0, 8, 0)
			if err != nil {
				return p, err
			}
			if i > 0 && p.Downsample[i] >= p.Downsample[i-1] {
				return p, formatErr("frame", "non-decreasing pass downsample")
			}
		}
		p.LastPass = make([]uint32, p.NumDS)
		for i := range p.NumDS {
			p.LastPass[i], err = br.readU32(0, 0, 1, 0, 2, 0, 0, 3)
			if err != nil {
				return p, err
			}
			if p.LastPass[i] >= p.NumPasses {
				return p, formatErr("frame", "last_pass >= num_passes")
			}
			if i > 0 && p.LastPass[i] <= p.LastPass[i-1] {
				return p, formatErr("frame", "non-increasing last_pass")
			}
		}
	}
	return p, nil
}

// readFrameHeader 对齐字节边界并从位流完整解析JXL帧头
// 入参: br 位流读取器, hdr 码流头配置, isPreview 是否为预览帧
// 返回: *frameHeader 解析得到的帧头指针, error 位流读取或格式错误
func readFrameHeader(br *bitReader, hdr *codestreamHeader, isPreview bool) (*frameHeader, error) {
	if err := br.zeroPadToByte(); err != nil {
		return nil, err
	}
	numExtra := len(hdr.extraChannels)
	fh := &frameHeader{
		frameType:      FrameRegular,
		encoding:       EncodingVarDCT,
		upsampling:     1,
		ecUpsampling:   make([]uint32, numExtra),
		groupSizeShift: 1,
		xQMScale:       2,
		bQMScale:       2,
		passes:         PassesInfo{NumPasses: 1},
		ecBlendingInfo: make([]BlendingInfo, numExtra),
		isLast:         true,
		restoration:    defaultRestorationFilter(),
	}
	for i := range numExtra {
		fh.ecUpsampling[i] = 1
	}
	if hdr.xybEncoded {
		fh.xQMScale = 3
	}
	imgW := hdr.width
	imgH := hdr.height
	if isPreview {
		imgW = hdr.preview.Width
		imgH = hdr.preview.Height
	}
	allDefault, err := br.readBool()
	if err != nil {
		return nil, err
	}
	if allDefault {
		fh.width = imgW
		fh.height = imgH
		fh.normalFrame = true
		fh.fullFrame = true
		fh.resetsCanvas = true
		return fh, nil
	}
	ft, err := br.readBits(2)
	if err != nil {
		return nil, err
	}
	fh.frameType = FrameType(ft)
	if isPreview && fh.frameType != FrameRegular {
		return nil, formatErr("frame", "preview frame must be regular")
	}
	enc, err := br.readBits(1)
	if err != nil {
		return nil, err
	}
	fh.encoding = Encoding(enc)
	if hdr.xybEncoded && fh.encoding == EncodingVarDCT {
		fh.xQMScale = 3
	} else {
		fh.xQMScale = 2
	}
	flags, err := br.readU64()
	if err != nil {
		return nil, err
	}
	fh.flags = FrameFlags(flags)
	const validFrameFlags = FlagNoise | FlagPatches | FlagSplines | FlagUseLFFrame | FlagSkipAdaptiveLFSmoothing
	if fh.flags&^validFrameFlags != 0 {
		return nil, unsupportedErr("frame", "unsupported frame flags")
	}
	if fh.frameType == FrameLF && (fh.flags&(FlagNoise|FlagPatches|FlagSplines)) != 0 {
		return nil, formatErr("frame", "LF frame forbids noise, patches and splines")
	}
	if !hdr.xybEncoded {
		fh.doYCbCr, err = br.readBool()
		if err != nil {
			return nil, err
		}
	}
	if fh.doYCbCr && (fh.flags&FlagUseLFFrame) == 0 {
		for i := range 3 {
			ju, err := br.readBits(2)
			if err != nil {
				return nil, err
			}
			fh.jpegUpsampling[i] = uint8(ju)
		}
	}
	if (fh.flags & FlagUseLFFrame) == 0 {
		fh.upsampling, err = br.readU32(1, 0, 2, 0, 4, 0, 8, 0)
		if err != nil {
			return nil, err
		}
		if fh.frameType == FrameLF && fh.upsampling != 1 {
			return nil, formatErr("frame", "LF frame must use upsampling 1")
		}
		for i := range numExtra {
			fh.ecUpsampling[i], err = br.readU32(1, 0, 2, 0, 4, 0, 8, 0)
			if err != nil {
				return nil, err
			}
			if fh.frameType == FrameLF && fh.ecUpsampling[i] != 1 {
				return nil, formatErr("frame", "LF frame extra channel must use upsampling 1")
			}
			totalECUp := uint64(fh.ecUpsampling[i]) << hdr.extraChannels[i].DimShift
			if totalECUp < uint64(fh.upsampling) {
				return nil, formatErr("frame", "extra channel effective upsampling less than colour upsampling")
			}
			if totalECUp > 8 {
				return nil, formatErr("frame", "extra channel effective upsampling exceeds 8")
			}
		}
	}
	if fh.encoding == EncodingModular {
		gs, err := br.readBits(2)
		if err != nil {
			return nil, err
		}
		fh.groupSizeShift = uint8(gs)
	}
	if hdr.xybEncoded && fh.encoding == EncodingVarDCT {
		xq, err := br.readBits(3)
		if err != nil {
			return nil, err
		}
		fh.xQMScale = uint8(xq)
		bq, err := br.readBits(3)
		if err != nil {
			return nil, err
		}
		fh.bQMScale = uint8(bq)
	}
	if fh.frameType != FrameReferenceOnly {
		fh.passes, err = readPassesInfo(br)
		if err != nil {
			return nil, err
		}
	}
	if fh.frameType == FrameLF {
		ll, err := br.readBits(2)
		if err != nil {
			return nil, err
		}
		fh.lfLevel = 1 + uint8(ll)
		if fh.lfLevel == 4 && (fh.flags&FlagUseLFFrame) != 0 {
			return nil, formatErr("frame", "LF level 4 frame cannot use LF frame")
		}
	}
	if fh.frameType != FrameLF {
		fh.haveCrop, err = br.readBool()
		if err != nil {
			return nil, err
		}
	}
	if isPreview && fh.haveCrop {
		return nil, formatErr("frame", "preview frame forbids custom size or origin")
	}
	if fh.haveCrop {
		if fh.frameType != FrameReferenceOnly {
			ux0, err := br.readU32(0, 8, 256, 11, 2304, 14, 18688, 30)
			if err != nil {
				return nil, err
			}
			uy0, err := br.readU32(0, 8, 256, 11, 2304, 14, 18688, 30)
			if err != nil {
				return nil, err
			}
			fh.x0 = unpackSigned(ux0)
			fh.y0 = unpackSigned(uy0)
		}
		fh.width, err = br.readU32(0, 8, 256, 11, 2304, 14, 18688, 30)
		if err != nil {
			return nil, err
		}
		fh.height, err = br.readU32(0, 8, 256, 11, 2304, 14, 18688, 30)
		if err != nil {
			return nil, err
		}
		if fh.width == 0 || fh.height == 0 {
			return nil, formatErr("frame", "zero cropped frame dimension")
		}
		if uint64(fh.width) > 1<<30 || uint64(fh.height) > 1<<30 || uint64(fh.width)*uint64(fh.height) > 1<<40 {
			return nil, formatErr("frame", "cropped frame dimensions exceed Level 10 limits")
		}
		if (fh.flags&FlagUseLFFrame) != 0 && (fh.x0 != 0 || fh.y0 != 0 || fh.width != imgW || fh.height != imgH) {
			return nil, formatErr("frame", "use_lf_frame forbids custom crop")
		}
	} else {
		fh.width = imgW
		fh.height = imgH
	}
	fh.normalFrame = fh.frameType == FrameRegular || fh.frameType == FrameSkipProgressive
	fh.fullFrame = !fh.haveCrop || (fh.x0 <= 0 && fh.y0 <= 0 && int64(fh.x0)+int64(fh.width) >= int64(imgW) && int64(fh.y0)+int64(fh.height) >= int64(imgH))
	fh.isLast = false
	if fh.normalFrame {
		fh.blendingInfo, err = readBlendingInfo(br, numExtra, fh.fullFrame)
		if err != nil {
			return nil, err
		}
		if isPreview && fh.blendingInfo.Mode != BlendReplace {
			return nil, formatErr("frame", "preview frame must use replace blend mode")
		}
		fh.resetsCanvas = fh.fullFrame && fh.blendingInfo.Mode == BlendReplace
		for i := range numExtra {
			fh.ecBlendingInfo[i], err = readBlendingInfo(br, numExtra, fh.fullFrame)
			if err != nil {
				return nil, err
			}
			if isPreview && fh.ecBlendingInfo[i].Mode != BlendReplace {
				return nil, formatErr("frame", "preview frame extra channel must use replace blend mode")
			}
		}
		if hdr.haveAnimation {
			fh.duration, err = br.readU32(0, 0, 1, 0, 0, 8, 0, 32)
			if err != nil {
				return nil, err
			}
			if hdr.animation.HaveTimecodes {
				tc, err := br.readBits(32)
				if err != nil {
					return nil, err
				}
				fh.timecode = uint32(tc)
			}
		}
		fh.isLast, err = br.readBool()
		if err != nil {
			return nil, err
		}
	}
	if fh.frameType != FrameLF && !fh.isLast {
		sr, err := br.readBits(2)
		if err != nil {
			return nil, err
		}
		fh.saveAsReference = uint8(sr)
	}
	fh.canReference = !fh.isLast && (fh.duration == 0 || fh.saveAsReference != 0) && fh.frameType != FrameLF
	fh.saveBeforeCT = !fh.normalFrame
	if fh.frameType == FrameReferenceOnly || (fh.resetsCanvas && fh.canReference) {
		fh.saveBeforeCT, err = br.readBool()
		if err != nil {
			return nil, err
		}
		if fh.frameType == FrameReferenceOnly && !fh.saveBeforeCT && (fh.width < imgW || fh.height < imgH) {
			return nil, formatErr("frame", "post-color-transform reference frame forbids invalid crop")
		}
	}
	nameLen, err := br.readU32(0, 0, 0, 4, 16, 5, 48, 10)
	if err != nil {
		return nil, err
	}
	if nameLen > 0 {
		nb := make([]byte, nameLen)
		for i := range nb {
			v, err := br.readBits(8)
			if err != nil {
				return nil, err
			}
			nb[i] = byte(v)
		}
		if !utf8.Valid(nb) {
			return nil, formatErr("frame", "invalid UTF-8 frame name")
		}
		fh.name = string(nb)
	}
	fh.restoration, err = readRestorationFilter(br, fh.encoding)
	if err != nil {
		return nil, err
	}
	if err := readExtensions(br); err != nil {
		return nil, err
	}
	return fh, nil
}

// permContext 计算Lehmer码熵解码或编码使用的上下文编号（上限为7）
// 入参: x 序列长度或前一项Lehmer码值
// 返回: int 熵上下文索引
func permContext(x uint32) int {
	c := int(ceilLog2(x + 1))
	if c > 7 {
		return 7
	}
	return c
}

// readPermutation 从位流熵解码Lehmer码并还原指定长度的索引置换表
// 入参: br 位流读取器, ed 熵解码器, size 置换表长度, skip 前缀跳过长度
// 返回: []int 还原得到的置换数组, error 越界或解码错误
func readPermutation(br *bitReader, ed *entropyDecoder, size, skip int) ([]int, error) {
	if size < 0 || skip < 0 || skip > size {
		return nil, formatErr("toc", "invalid permutation bounds")
	}
	endVal, err := ed.readUint(br, permContext(uint32(size)))
	if err != nil {
		return nil, err
	}
	if uint64(endVal) > uint64(size-skip) {
		return nil, formatErr("toc", "permutation end exceeds size - skip")
	}
	end := int(endVal)
	lehmer := make([]int, size)
	for i := skip; i < skip+end; i++ {
		var prev uint32
		if i > skip {
			prev = uint32(lehmer[i-1])
		}
		v, err := ed.readUint(br, permContext(prev))
		if err != nil {
			return nil, err
		}
		if uint64(v) >= uint64(size-i) {
			return nil, formatErr("toc", "lehmer code out of range")
		}
		lehmer[i] = int(v)
	}
	bit := make([]int, size+1)
	for i := 1; i <= size; i++ {
		bit[i]++
		if p := i + (i & -i); p <= size {
			bit[p] += bit[i]
		}
	}
	maxBit := 1
	for maxBit<<1 <= size {
		maxBit <<= 1
	}
	perm := make([]int, size)
	for i := range size {
		target := lehmer[i]
		pos := 0
		for step := maxBit; step > 0; step >>= 1 {
			next := pos + step
			if next <= size && bit[next] <= target {
				target -= bit[next]
				pos = next
			}
		}
		perm[i] = pos
		for j := pos + 1; j <= size; j += j & -j {
			bit[j]--
		}
	}
	return perm, nil
}

// encodePermutationTokens 将置换数组编码为JXL标准Lehmer码熵令牌切片
// 入参: perm 长度为size的索引置换数组, skip 前缀恒等跳过长度
// 返回: []entropyToken 对应8上下文熵流的Lehmer码令牌切片
func encodePermutationTokens(perm []int, skip int) []entropyToken {
	size := len(perm)
	if size == 0 || skip < 0 || skip >= size {
		return []entropyToken{{ctx: uint16(permContext(uint32(size))), val: 0}}
	}
	bit := make([]int, size+1)
	for i := 1; i <= size; i++ {
		bit[i]++
		if p := i + (i & -i); p <= size {
			bit[p] += bit[i]
		}
	}
	lehmer := make([]int, size)
	for i := range size {
		v := perm[i]
		rank := 0
		for j := v; j > 0; j -= j & -j {
			rank += bit[j]
		}
		lehmer[i] = rank
		for j := v + 1; j <= size; j += j & -j {
			bit[j]--
		}
	}
	end := size - skip
	for end > 0 && lehmer[skip+end-1] == 0 {
		end--
	}
	tokens := make([]entropyToken, 0, end+1)
	tokens = append(tokens, entropyToken{ctx: uint16(permContext(uint32(size))), val: uint32(end)})
	for i := skip; i < skip+end; i++ {
		var prev uint32
		if i > skip {
			prev = uint32(lehmer[i-1])
		}
		tokens = append(tokens, entropyToken{ctx: uint16(permContext(prev)), val: uint32(lehmer[i])})
	}
	return tokens
}

// readFrameTOC 从位流解析帧TOC目录，包含可选分段置换及各分段字节长度与偏移
// 入参: br 位流读取器, numSections 期望的分段总数
// 返回: *frameTOC 解析得到的帧TOC指针, error 格式或越界错误
func readFrameTOC(br *bitReader, numSections int) (*frameTOC, error) {
	return readFrameTOCEx(br, numSections, false)
}

// readFrameTOCEx 从位流解析帧TOC目录，并按allowPartial决定是否允许截断载荷继续解析
// 入参: br 位流读取器, numSections 期望的分段总数, allowPartial 是否允许帧载荷长度小于TOC声明总长
// 返回: *frameTOC 解析得到的帧TOC指针, error 格式或越界错误
func readFrameTOCEx(br *bitReader, numSections int, allowPartial bool) (*frameTOC, error) {
	return readFrameTOCExCtx(context.Background(), br, numSections, allowPartial, Limits{})
}

// readFrameTOCExCtx 在上下文取消与资源限制下解析帧TOC目录
// 入参: ctx 用于取消控制的上下文, br 位流读取器, numSections 期望的分段总数, allowPartial 是否允许帧载荷长度小于TOC声明总长, limits 资源上限配置
// 返回: *frameTOC 解析得到的帧TOC指针, error 取消、超限、格式或越界错误
func readFrameTOCExCtx(ctx context.Context, br *bitReader, numSections int, allowPartial bool, limits Limits) (*frameTOC, error) {
	return readFrameTOCWithRemCtx(ctx, br, numSections, uint64(len(br.data)), allowPartial, limits)
}

// readFrameTOCWithRemCtx 在上下文取消与资源限制下解析帧TOC目录，并按逻辑可用总长度availTotal校验分段总长
// 入参: ctx 用于取消控制的上下文, br 位流读取器, numSections 期望的分段总数, availTotal 从位流起点算起的逻辑可用总字节数, allowPartial 是否允许帧载荷长度小于TOC声明总长, limits 资源上限配置
// 返回: *frameTOC 解析得到的帧TOC指针, error 取消、超限、格式或越界错误
func readFrameTOCWithRemCtx(ctx context.Context, br *bitReader, numSections int, availTotal uint64, allowPartial bool, limits Limits) (*frameTOC, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if numSections <= 0 || numSections > maxTOCSections {
		return nil, formatErr("toc", "invalid section count")
	}
	permuted, err := br.readBool()
	if err != nil {
		return nil, err
	}
	toc := &frameTOC{}
	var perm []int
	if permuted {
		ed, err := newEntropyDecoderCtx(ctx, br, 8, limits, 0)
		if err != nil {
			return nil, err
		}
		defer ed.release()
		perm, err = readPermutation(br, ed, numSections, 0)
		if err != nil {
			return nil, err
		}
		if err := ed.finish(br); err != nil {
			return nil, err
		}
	}
	if err := br.zeroPadToByte(); err != nil {
		return nil, err
	}
	rawSizes := make([]uint32, numSections)
	rawOffsets := make([]uint64, numSections)
	var sum uint64
	for i := range numSections {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		sz, err := br.readU32(0, 10, 1024, 14, 17408, 22, 4211712, 30)
		if err != nil {
			return nil, err
		}
		rawSizes[i] = sz
		rawOffsets[i] = sum
		nextSum, carry := bits.Add64(sum, uint64(sz), 0)
		if carry != 0 {
			return nil, formatErr("toc", "frame TOC total length overflow")
		}
		sum = nextSum
	}
	toc.totalLen = sum
	if permuted {
		toc.sizes = make([]uint32, numSections)
		toc.offsets = make([]uint64, numSections)
		for i := range numSections {
			p := perm[i]
			toc.offsets[i] = rawOffsets[p]
			toc.sizes[i] = rawSizes[p]
		}
	} else {
		toc.offsets = rawOffsets
		toc.sizes = rawSizes
	}
	if err := br.zeroPadToByte(); err != nil {
		return nil, err
	}
	off := uint64(br.byteOffset())
	var rem uint64
	if availTotal > off {
		rem = availTotal - off
	}
	if !allowPartial && toc.totalLen > rem {
		return nil, formatErr("toc", "frame TOC total length exceeds remaining data")
	}
	return toc, nil
}

// writePermutation 将索引置换表转换为Lehmer码并前缀熵编码写入位流
// 入参: bw 位流写入器, perm 索引置换数组
func writePermutation(bw *bitWriter, perm []int) {
	tokens := encodePermutationTokens(perm, 0)
	encodeEntropyStreamPrefix(bw, 8, tokens, []uint8{0, 1, 2, 3, 4, 5, 6, 7}, nil)
}

// buildCenterFirstOrder 按距指定焦点或图像中心切比雪夫同心方环顺时针螺旋顺序构造TOC分段置换表与码流写入顺序
// 入参: numGroups 分组总数, numLFGroups LF分组总数, numPasses Pass总数, gxCount 水平分组列数, gyCount 垂直分组行数, centerGX 目标水平分组索引（负数取几何中心）, centerGY 目标垂直分组索引（负数取几何中心）
// 返回: []int 逻辑索引到码流位置的置换表, []int 按码流顺序排列的逻辑分段索引
func buildCenterFirstOrder(numGroups, numLFGroups, numPasses, gxCount, gyCount, centerGX, centerGY int) ([]int, []int) {
	numSections := 2 + numLFGroups + numGroups*numPasses
	cx := gxCount / 2
	if centerGX >= 0 {
		cx = min(centerGX, gxCount-1)
	}
	cy := gyCount / 2
	if centerGY >= 0 {
		cy = min(centerGY, gyCount-1)
	}
	order := make([]int, 0, numGroups)
	maxR := max(max(cx, gxCount-1-cx), max(cy, gyCount-1-cy))
	order = append(order, cy*gxCount+cx)
	for r := 1; r <= maxR; r++ {
		if ty := cy - r; ty >= 0 && ty < gyCount {
			xLo := max(0, cx-r)
			xHi := min(gxCount-1, cx+r-1)
			for gx := xLo; gx <= xHi; gx++ {
				order = append(order, ty*gxCount+gx)
			}
		}
		if rx := cx + r; rx >= 0 && rx < gxCount {
			yLo := max(0, cy-r)
			yHi := min(gyCount-1, cy+r-1)
			for gy := yLo; gy <= yHi; gy++ {
				order = append(order, gy*gxCount+rx)
			}
		}
		if by := cy + r; by >= 0 && by < gyCount {
			xHi := min(gxCount-1, cx+r)
			xLo := max(0, cx-r+1)
			for gx := xHi; gx >= xLo; gx-- {
				order = append(order, by*gxCount+gx)
			}
		}
		if lx := cx - r; lx >= 0 && lx < gxCount {
			yHi := min(gyCount-1, cy+r)
			yLo := max(0, cy-r+1)
			for gy := yHi; gy >= yLo; gy-- {
				order = append(order, gy*gxCount+lx)
			}
		}
	}
	secByStream := make([]int, 0, numSections)
	secByStream = append(secByStream, 0)
	for lfg := range numLFGroups {
		secByStream = append(secByStream, 1+lfg)
	}
	secByStream = append(secByStream, 1+numLFGroups)
	for p := range numPasses {
		base := 2 + numLFGroups + p*numGroups
		for _, g := range order {
			secByStream = append(secByStream, base+g)
		}
	}
	perm := make([]int, numSections)
	for streamPos, logicalIdx := range secByStream {
		perm[logicalIdx] = streamPos
	}
	return perm, secByStream
}

// writeFrameTOCWithPerm 写入可选带分段置换表的帧TOC目录
// 入参: bw 位流写入器, sizes 按码流顺序排列的各分段字节长度, perm 分段置换表
// 返回: error 写入长度越界错误
func writeFrameTOCWithPerm(bw *bitWriter, sizes []uint32, perm []int) error {
	if len(perm) == len(sizes) && len(perm) > 1 {
		bw.writeBool(true)
		writePermutation(bw, perm)
	} else {
		bw.writeBool(false)
	}
	bw.zeroPadToByte()
	for _, sz := range sizes {
		if err := bw.writeU32(sz, 0, 10, 1024, 14, 17408, 22, 4211712, 30); err != nil {
			return err
		}
	}
	bw.zeroPadToByte()
	return nil
}

// writeFrameTOC 写入无置换的顺序帧TOC目录
// 入参: bw 位流写入器, sizes 各分段字节长度
// 返回: error 写入长度越界错误
func writeFrameTOC(bw *bitWriter, sizes []uint32) error {
	return writeFrameTOCWithPerm(bw, sizes, nil)
}

// codedSize 计算经上采样倍率与LF帧层级折算后的实际编码宽高
// 返回: int 编码宽度, int 编码高度
func (fh *frameHeader) codedSize() (int, int) {
	w := int(fh.width)
	h := int(fh.height)
	if fh.upsampling > 1 {
		u := int(fh.upsampling)
		w = (w + u - 1) / u
		h = (h + u - 1) / u
	}
	if fh.lfLevel > 0 {
		s := 1 << (3 * fh.lfLevel)
		w = (w + s - 1) / s
		h = (h + s - 1) / s
	}
	return w, h
}

// groupDim 根据groupSizeShift返回单个分组的边长像素数
// 返回: int 分组边长
func (fh *frameHeader) groupDim() int {
	return 128 << fh.groupSizeShift
}

// groupCounts 计算当前帧的分组数、LF分组数与TOC分段总数
// 返回: int 分组总数, int LF分组总数, int TOC分段总数
func (fh *frameHeader) groupCounts() (numGroups, numLFGroups, numSections int) {
	w, h := fh.codedSize()
	gd := uint64(fh.groupDim())
	gx := (uint64(w) + gd - 1) / gd
	gy := (uint64(h) + gd - 1) / gd
	hiG, ngU := bits.Mul64(gx, gy)
	lfgd := gd * 8
	lfx := (uint64(w) + lfgd - 1) / lfgd
	lfy := (uint64(h) + lfgd - 1) / lfgd
	hiLF, nlfU := bits.Mul64(lfx, lfy)
	maxIntU := uint64(int(^uint(0) >> 1))
	if hiG != 0 || hiLF != 0 || ngU > maxIntU || nlfU > maxIntU {
		return 0, 0, maxTOCSections + 1
	}
	numGroups = int(ngU)
	numLFGroups = int(nlfU)
	if numGroups == 1 && fh.passes.NumPasses == 1 {
		numSections = 1
	} else {
		hiP, gpU := bits.Mul64(ngU, uint64(fh.passes.NumPasses))
		if hiP != 0 || gpU > maxIntU || nlfU > maxIntU-2 || gpU > maxIntU-2-nlfU {
			return numGroups, numLFGroups, maxTOCSections + 1
		}
		numSections = int(2 + nlfU + gpU)
	}
	return numGroups, numLFGroups, numSections
}

// toInfo 将内部帧头结构转换为公开的FrameInfo摘要副本
// 返回: FrameInfo 公开帧元信息
func (fh *frameHeader) toInfo() FrameInfo {
	return FrameInfo{
		Type:           fh.frameType,
		Encoding:       fh.encoding,
		Flags:          fh.flags,
		DoYCbCr:        fh.doYCbCr,
		JPEGUpsampling: fh.jpegUpsampling,
		Upsampling:     fh.upsampling,
		ECUpsampling:   append([]uint32(nil), fh.ecUpsampling...),
		GroupSizeShift: fh.groupSizeShift,
		Width:          int(fh.width),
		Height:         int(fh.height),
		X0:             int(fh.x0),
		Y0:             int(fh.y0),
		HaveCrop:       fh.haveCrop,
		Duration:       fh.duration,
		Timecode:       fh.timecode,
		IsLast:         fh.isLast,
		Name:           fh.name,
		Blend:          fh.blendingInfo,
		ECBlend:        append([]BlendingInfo(nil), fh.ecBlendingInfo...),
		Passes: PassesInfo{
			NumPasses:  fh.passes.NumPasses,
			NumDS:      fh.passes.NumDS,
			Shift:      append([]uint8(nil), fh.passes.Shift...),
			Downsample: append([]uint32(nil), fh.passes.Downsample...),
			LastPass:   append([]uint32(nil), fh.passes.LastPass...),
		},
	}
}
