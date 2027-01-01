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
	"bytes"
	"context"
	"errors"
	"image"
	"image/color"
	"io"
	"math"
	"math/bits"
	"sync"
	"time"
)

// errStopFrames 表示在首帧解码完成后提前终止帧迭代的内部哨兵错误
var errStopFrames = errors.New("stop frame iteration")

// Decoder 表示可复用的JXL图像与动画解码器，支持多Goroutine并发调用只读及独立解码方法，不可按值复制，调用Close释放内部资源且不关闭外部输入流
type Decoder struct {
	mu          sync.Mutex
	closed      bool
	opts        DecodeOptions
	container   *parsedContainer
	header      *codestreamHeader
	info        Info
	framesStart int
}

// FrameIterator 表示持有参考帧会话状态的顺序逐帧解码迭代器（非并发安全，限单Goroutine使用），支持重置、跳帧、按索引或时间戳定位与O(N)流式播放多帧动画
type FrameIterator struct {
	pc             *parsedContainer
	framesStart    int
	br             *bitReader
	hdr            *codestreamHeader
	opts           DecodeOptions
	outROI         *image.Rectangle
	rawROI         *image.Rectangle
	st             decodeSessionState
	emitted        int
	curFrameIdx    int
	curTicks       uint64
	lastVisZeroDur bool
	done           bool
}

// decodeSessionState 维护多帧解码过程中的参考帧缓冲、LF帧缓冲、色彩预混合标记及可见与不可见帧计数
type decodeSessionState struct {
	refs            [4]*refFrameBuffer
	lfFrames        [4]*refFrameBuffer
	visFrameIdx     uint64
	invisFrameIdx   uint64
	fromIndexSeek   bool
	usedPreBlendICC bool
	strictLevel     uint8
	invisPixels     uint64
}

// bytesSliceCapture 实现io.Writer接口以从bytes.Reader.WriteTo零拷贝捕获只读底层字节切片
type bytesSliceCapture struct {
	data []byte
}

// NewDecoder 从io.Reader初始化JXL解码器并解析容器与图像头
// 入参: ctx 用于取消控制的Context, r 输入字节流读取器, opts 可选解码选项
// 返回: *Decoder 初始化后的解码器, error 输入读取、超限或格式错误
func NewDecoder(ctx context.Context, r io.Reader, opts *DecodeOptions) (*Decoder, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if r == nil {
		return nil, formatErr("decoder", "nil reader")
	}
	var o DecodeOptions
	if opts != nil {
		o = *opts
	}
	if err := validateDecodeOptions(o); err != nil {
		return nil, err
	}
	if br, ok := r.(*bytes.Reader); ok {
		rem := uint64(br.Len())
		if err := checkLimitsInput(o.Limits, rem); err != nil {
			return nil, err
		}
		if err := checkLimitsMemory(o.Limits, rem, "input buffer"); err != nil {
			return nil, err
		}
		return newDecoderFromBytes(ctx, consumeBytesReader(br), o)
	}
	data, err := readAllWithLimits(ctx, r, o.Limits)
	if err != nil {
		return nil, err
	}
	return newDecoderFromBytes(ctx, data, o)
}

// NewDecoderBytes 从只读内存字节切片零拷贝初始化JXL解码器并解析容器与图像头，调用方在解码器关闭前不得修改data底层内容
// 入参: ctx 用于取消控制的Context, data 完整JXL容器或裸码流字节切片, opts 可选解码选项
// 返回: *Decoder 初始化后的解码器, error 取消、超限或格式错误
func NewDecoderBytes(ctx context.Context, data []byte, opts *DecodeOptions) (*Decoder, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	var o DecodeOptions
	if opts != nil {
		o = *opts
	}
	if err := validateDecodeOptions(o); err != nil {
		return nil, err
	}
	return newDecoderFromBytes(ctx, data, o)
}

// NewDecoderAt 从io.ReaderAt与总字节长度按需初始化JXL解码器，仅读取容器元数据盒与码流头而不一次性拷贝整份主码流
// 入参: ctx 用于取消控制的Context, r 支持随机读取的数据源, size 输入总字节数, opts 可选解码选项
// 返回: *Decoder 初始化后的解码器, error 输入读取、超限或格式错误
func NewDecoderAt(ctx context.Context, r io.ReaderAt, size int64, opts *DecodeOptions) (*Decoder, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if r == nil || size < 0 {
		return nil, formatErr("decoder", "invalid ReaderAt or negative size")
	}
	var o DecodeOptions
	if opts != nil {
		o = *opts
	}
	if err := validateDecodeOptions(o); err != nil {
		return nil, err
	}
	if br, ok := r.(*bytes.Reader); ok {
		raw := peekBytesReader(br)
		if size <= int64(len(raw)) {
			return newDecoderFromBytes(ctx, raw[:size], o)
		}
	}
	pc, err := parseContainerOrCodestreamAt(ctx, r, size, o.Limits, o.AllowPartialFiles)
	if err != nil {
		return nil, err
	}
	return newDecoderFromParsed(ctx, pc, o)
}

// consumeBytesReader 通过WriteTo零拷贝提取bytes.Reader剩余未读字节切片并推进其游标至末尾
// 入参: br 标准库字节切片读取器
// 返回: []byte 剩余未读字节切片
func consumeBytesReader(br *bytes.Reader) []byte {
	var capW bytesSliceCapture
	_, _ = br.WriteTo(&capW)
	return capW.data
}

// peekBytesReader 对bytes.Reader执行值拷贝后从偏移0零拷贝提取完整底层字节切片，不修改原读取器游标
// 入参: br 标准库字节切片读取器
// 返回: []byte 完整底层只读字节切片
func peekBytesReader(br *bytes.Reader) []byte {
	cp := *br
	_, _ = cp.Seek(0, io.SeekStart)
	var capW bytesSliceCapture
	_, _ = cp.WriteTo(&capW)
	return capW.data
}

// newDecoderFromBytes 从完整字节切片解析JXL容器或裸码流并构造解码器实例
// 入参: ctx 用于取消控制的Context, data 完整输入字节数据, opts 解码选项
// 返回: *Decoder 解码器实例, error 容器或码流头解析错误
func newDecoderFromBytes(ctx context.Context, data []byte, opts DecodeOptions) (*Decoder, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	pc, err := parseContainerOrCodestreamCtx(ctx, data, opts.Limits, opts.AllowPartialFiles)
	if err != nil {
		return nil, err
	}
	return newDecoderFromParsed(ctx, pc, opts)
}

// newDecoderFromParsed 从已解析的容器元数据与稀疏或内存码流源构造解码器实例，仅按需读取最小码流头前缀
// 入参: ctx 用于取消控制的Context, pc 已解析的容器与码流源, opts 解码选项
// 返回: *Decoder 解码器实例, error 码流头解析、取消或档次校验错误
func newDecoderFromParsed(ctx context.Context, pc *parsedContainer, opts DecodeOptions) (*Decoder, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	opts.Warning = syncWarningFunc(opts.Warning)
	if opts.Warning != nil {
		for i, b := range pc.boxes {
			switch b.Type {
			case [4]byte{'j', 'x', 'l', 'l'}, [4]byte{'j', 'x', 'l', 'c'}, [4]byte{'j', 'x', 'l', 'p'},
				[4]byte{'E', 'x', 'i', 'f'}, [4]byte{'x', 'm', 'l', ' '}, [4]byte{'j', 'u', 'm', 'b'},
				[4]byte{'j', 'x', 'l', 'i'}, [4]byte{'j', 'h', 'g', 'm'}, [4]byte{'j', 'b', 'r', 'd'}:
			default:
				var off int64
				if i < len(pc.boxOffsets) {
					off = pc.boxOffsets[i]
				}
				opts.Warning(Diagnostic{Offset: off, Message: "unrecognized container box: " + string(b.Type[:])})
			}
		}
	}
	if pc.source == nil && pc.codestream != nil {
		pc.source = newMemoryCodestreamSource(pc.codestream)
	}
	hdr, framesStart, err := readCodestreamHeaderFromSource(ctx, pc.source, opts.Limits)
	if err != nil {
		return nil, err
	}
	if opts.StrictLevel {
		if err := validateStrictCodestreamLevel(hdr, pc.level); err != nil {
			return nil, err
		}
	}
	info := infoFromHeaderAndContainer(hdr, pc, opts)
	return &Decoder{
		opts:        opts,
		container:   pc,
		header:      hdr,
		info:        info,
		framesStart: framesStart,
	}, nil
}

// validateDecodeOptions 校验DecodeOptions各数值与枚举字段合法性，拒绝负数、NaN、非支持降采样倍率与越界渐进档位
// 入参: o 待校验的解码选项
// 返回: error 选项非法时返回FormatError，否则返回nil
func validateDecodeOptions(o DecodeOptions) error {
	if o.Workers < 0 {
		return formatErr("decoder", "negative Workers count")
	}
	if o.MaxPasses < 0 {
		return formatErr("decoder", "negative MaxPasses")
	}
	if o.Downsampling != 0 && o.Downsampling != 1 && o.Downsampling != 2 && o.Downsampling != 4 && o.Downsampling != 8 {
		return formatErr("decoder", "Downsampling must be 0, 1, 2, 4 or 8")
	}
	if o.ProgressiveDetail > ProgressiveGroup {
		return formatErr("decoder", "invalid ProgressiveDetail value")
	}
	if math.IsNaN(float64(o.DisplayNits)) || math.IsInf(float64(o.DisplayNits), 0) || o.DisplayNits < 0 {
		return formatErr("decoder", "invalid DisplayNits")
	}
	return nil
}

// syncWarningFunc 将外部非致命诊断回调包装为并发安全的互斥调用函数
// 入参: fn 调用方提供的原始告警回调（可为nil）
// 返回: func(Diagnostic) 线程安全的诊断回调包装函数
func syncWarningFunc(fn func(Diagnostic)) func(Diagnostic) {
	if fn == nil {
		return nil
	}
	var mu sync.Mutex
	return func(d Diagnostic) {
		mu.Lock()
		fn(d)
		mu.Unlock()
	}
}

// ensureCodestream 获取完整连续的JXL码流切片，内存源零拷贝返回，稀疏ReaderAt源按需物化
// 入参: ctx 用于取消控制的Context, pc 容器解析结果, limits 资源上限配置
// 返回: []byte 连续码流字节切片, error 取消、超限或读取错误
func ensureCodestream(ctx context.Context, pc *parsedContainer, limits Limits) ([]byte, error) {
	if pc == nil {
		return nil, formatErr("decoder", "nil container")
	}
	if pc.codestream != nil {
		return pc.codestream, nil
	}
	if pc.source == nil {
		return nil, formatErr("decoder", "missing codestream source")
	}
	return pc.source.materialize(ctx, 0, limits)
}

// readCodestreamHeaderFromSource 从码流源增量按需读取最小前缀并解析CodestreamHeader与首帧起始字节偏移
// 入参: ctx 用于取消控制的Context, src 码流随机访问源, limits 资源上限配置
// 返回: *codestreamHeader 解析得到的码流头, int 字节对齐后的首帧起始偏移, error 取消、超限或格式错误
func readCodestreamHeaderFromSource(ctx context.Context, src *codestreamSource, limits Limits) (*codestreamHeader, int, error) {
	if src == nil {
		return nil, 0, formatErr("decoder", "missing codestream source")
	}
	if src.data != nil {
		br := newBitReader(src.data)
		hdr, err := readCodestreamHeaderCtx(ctx, br, limits)
		if err != nil {
			return nil, 0, err
		}
		if err := br.zeroPadToByte(); err != nil {
			return nil, 0, err
		}
		return hdr, br.byteOffset(), nil
	}
	total := src.length()
	chunk := int64(4096)
	for {
		if err := ctx.Err(); err != nil {
			return nil, 0, err
		}
		buf, err := src.readUpTo(ctx, 0, chunk, limits)
		if err != nil {
			return nil, 0, err
		}
		br := newBitReader(buf)
		hdr, perr := readCodestreamHeaderCtx(ctx, br, limits)
		if perr == nil {
			if zerr := br.zeroPadToByte(); zerr != nil {
				return nil, 0, zerr
			}
			return hdr, br.byteOffset(), nil
		}
		if int64(len(buf)) >= total || errors.Is(perr, ErrLimit) || errors.Is(perr, ErrUnsupported) || ctx.Err() != nil {
			return nil, 0, perr
		}
		needMore := br.overrun > 0 || br.remainingBits() <= 64 || errors.Is(perr, io.EOF) || errors.Is(perr, io.ErrUnexpectedEOF)
		if !needMore {
			var fe *FormatError
			if errors.As(perr, &fe) && fe.Detail == "unexpected end of bitstream" {
				needMore = true
			}
		}
		if !needMore {
			return nil, 0, perr
		}
		if chunk > total/2 {
			chunk = total
		} else {
			chunk *= 2
		}
	}
}

// infoFromHeaderAndContainer 根据码流头与容器解析结果组装公开Info结构并同步方向变换尺寸
// 入参: hdr 已解析的码流头, pc 已解析的容器元数据结构, opts 解码选项
// 返回: Info 组装完成的图像与容器元信息
func infoFromHeaderAndContainer(hdr *codestreamHeader, pc *parsedContainer, opts DecodeOptions) Info {
	noRotate := opts.KeepOrientation || opts.Uncoalesced
	dispW, dispH := hdr.orientedSize()
	if noRotate {
		dispW, dispH = int(hdr.width), int(hdr.height)
	}
	intrW, intrH := dispW, dispH
	if hdr.haveIntrSize {
		intrW, intrH = int(hdr.intrWidth), int(hdr.intrHeight)
		if !noRotate && hdr.orientation >= OrientationTranspose {
			intrW, intrH = intrH, intrW
		}
	}
	var upWeights *UpsamplingWeights
	if hdr.hasCustomUp2 || hdr.hasCustomUp4 || hdr.hasCustomUp8 || hdr.up2Weights != defaultUp2Weights || hdr.up4Weights != defaultUp4Weights || hdr.up8Weights != defaultUp8Weights {
		upWeights = &UpsamplingWeights{
			Up2: hdr.up2Weights,
			Up4: hdr.up4Weights,
			Up8: hdr.up8Weights,
		}
	}
	prevInfo := hdr.preview
	if hdr.havePreview && !noRotate && hdr.orientation >= OrientationTranspose {
		prevInfo.Width, prevInfo.Height = prevInfo.Height, prevInfo.Width
	}
	var infoBoxes []Box
	if len(pc.boxes) > 0 {
		infoBoxes = make([]Box, len(pc.boxes))
		for i, b := range pc.boxes {
			if b.Type == [4]byte{'j', 'x', 'l', 'c'} || b.Type == [4]byte{'j', 'x', 'l', 'p'} {
				infoBoxes[i] = Box{Type: b.Type, Compressed: b.Compressed}
			} else {
				infoBoxes[i] = Box{Type: b.Type, Compressed: b.Compressed, Data: append([]byte(nil), b.Data...)}
			}
		}
	}
	return Info{
		Format:             pc.format,
		Level:              pc.level,
		Width:              dispW,
		Height:             dispH,
		CodedWidth:         int(hdr.width),
		CodedHeight:        int(hdr.height),
		IntrinsicWidth:     intrW,
		IntrinsicHeight:    intrH,
		Orientation:        hdr.orientation,
		BitDepth:           hdr.bitDepth,
		Modular16Bit:       hdr.modular16Bit,
		XYBEncoded:         hdr.xybEncoded,
		ColorEncoding:      hdr.colorEncoding,
		ICCProfile:         append([]byte(nil), hdr.iccProfile...),
		ToneMapping:        hdr.toneMapping,
		OpsinInverseMatrix: hdr.opsinMatrix,
		UpsamplingWeights:  upWeights,
		ExtraChannels:      append([]ExtraChannelInfo(nil), hdr.extraChannels...),
		HavePreview:        hdr.havePreview,
		Preview:            prevInfo,
		HaveAnimation:      hdr.haveAnimation,
		Animation:          hdr.animation,
		Exif:               append([]byte(nil), pc.exif...),
		Exifs:              pc.exifs,
		ExifTIFFOffset:     pc.exifTIFFOffset,
		ExifTIFFOffsets:    append([]uint32(nil), pc.exifOffsets...),
		XML:                pc.xml,
		JUMBF:              pc.jumbf,
		FrameIndex:         pc.frameIndex,
		GainMap:            pc.gainMap,
		HasJPEGReconstruct: len(pc.jbrd) > 0,
		Boxes:              infoBoxes,
	}
}

// checkFrameLimits 校验帧尺寸、分组数量与估算工作内存是否符合资源限制
// 入参: limits 解码资源限制, hdr 码流头配置, fh 帧头配置
// 返回: int 分组总数, int LF分组总数, int TOC分段总数, error 尺寸非法、溢出或超限错误
func checkFrameLimits(limits Limits, hdr *codestreamHeader, fh *frameHeader) (numGroups, numLFGroups, numSections int, err error) {
	if fh.width == 0 || fh.height == 0 {
		return 0, 0, 0, formatErr("frame", "zero frame dimensions")
	}
	if err := checkLimitsPixels(limits, uint64(fh.width), uint64(fh.height)); err != nil {
		return 0, 0, 0, err
	}
	codedW, codedH := fh.codedSize()
	if codedW <= 0 || codedH <= 0 {
		return 0, 0, 0, formatErr("frame", "invalid coded frame dimensions")
	}
	if err := checkLimitsPixels(limits, uint64(codedW), uint64(codedH)); err != nil {
		return 0, 0, 0, err
	}
	gd := uint64(fh.groupDim())
	gx := (uint64(codedW) + gd - 1) / gd
	gy := (uint64(codedH) + gd - 1) / gd
	maxIntU := uint64(int(^uint(0) >> 1))
	if gx > 0 && gy > maxIntU/gx {
		return 0, 0, 0, formatErr("frame", "group count overflow")
	}
	ng := gx * gy
	lfgd := gd * 8
	lfx := (uint64(codedW) + lfgd - 1) / lfgd
	lfy := (uint64(codedH) + lfgd - 1) / lfgd
	if lfx > 0 && lfy > maxIntU/lfx {
		return 0, 0, 0, formatErr("frame", "LF group count overflow")
	}
	nlfg := lfx * lfy
	var nsec uint64
	if ng == 1 && fh.passes.NumPasses == 1 {
		nsec = 1
	} else {
		np := uint64(fh.passes.NumPasses)
		if np > 0 && ng > (maxIntU-2-nlfg)/np {
			return 0, 0, 0, formatErr("frame", "section count overflow")
		}
		nsec = 2 + nlfg + ng*np
	}
	numChans := uint64(hdr.colorChannels() + len(hdr.extraChannels))
	if fh.doYCbCr || hdr.xybEncoded || fh.encoding == EncodingVarDCT {
		numChans = uint64(3 + len(hdr.extraChannels))
	}
	hiP, pixels := bits.Mul64(uint64(fh.width), uint64(fh.height))
	if hiP != 0 || pixels > maxIntU {
		return 0, 0, 0, formatErr("frame", "frame pixel count overflow")
	}
	hiC, codedPixels := bits.Mul64(uint64(codedW), uint64(codedH))
	if hiC != 0 || codedPixels > maxIntU {
		return 0, 0, 0, formatErr("frame", "coded frame pixel count overflow")
	}
	hiH, canvasPixels := bits.Mul64(uint64(hdr.width), uint64(hdr.height))
	if hiH != 0 || canvasPixels > maxIntU {
		return 0, 0, 0, formatErr("frame", "canvas pixel count overflow")
	}
	maxPixels := max(max(pixels, codedPixels), canvasPixels)
	bytesPerPixel := numChans * 8
	if fh.encoding == EncodingVarDCT {
		bytesPerPixel += 16
	}
	hiM, pixMem := bits.Mul64(maxPixels, bytesPerPixel)
	hiS, secMem := bits.Mul64(nsec, 24)
	estMem, carry := bits.Add64(pixMem, secMem, 0)
	if hiM != 0 || hiS != 0 || carry != 0 {
		estMem = math.MaxUint64
	}
	if err := checkLimitsMemory(limits, estMem, "frame working memory"); err != nil {
		return 0, 0, 0, err
	}
	return int(ng), int(nlfg), int(nsec), nil
}

// readLFChannelDequant 从位流读取低频通道反量化权重并除以128归一化
// 入参: br 位流读取器
// 返回: [3]float32 三通道低频反量化权重, error 位流读取错误
func readLFChannelDequant(br *bitReader) ([3]float32, error) {
	weights := [3]float32{1.0 / 32.0, 1.0 / 4.0, 1.0 / 2.0}
	allDefault, err := br.readBool()
	if err != nil {
		return weights, err
	}
	if !allDefault {
		for i := range 3 {
			weights[i], err = br.readF16()
			if err != nil {
				return weights, err
			}
			if math.IsNaN(float64(weights[i])) || math.IsInf(float64(weights[i]), 0) || weights[i] < 1e-8 {
				return weights, formatErr("frame", "invalid LF channel dequant weight")
			}
		}
	}
	for i := range 3 {
		weights[i] /= 128.0
	}
	return weights, nil
}

// skipPreviewFrame 跳过码流头后的内嵌预览帧，并在允许部分文件截断时返回是否已提前结束
// 入参: br 位流读取器, hdr 码流头配置, level 容器声明档次（5或10）, opts 解码选项
// 返回: bool 是否因部分文件截断导致后续无主帧, error 预览帧头或长度解析错误
func skipPreviewFrame(br *bitReader, hdr *codestreamHeader, level uint8, opts DecodeOptions) (bool, error) {
	return skipPreviewFrameCtx(context.Background(), br, hdr, level, opts)
}

// skipPreviewFrameCtx 在上下文取消与资源限制下跳过码流头后的内嵌预览帧
// 入参: ctx 用于取消控制的上下文, br 位流读取器, hdr 码流头配置, level 容器声明档次（5或10）, opts 解码选项
// 返回: bool 是否因部分文件截断导致后续无主帧, error 取消、超限或预览帧头与长度解析错误
func skipPreviewFrameCtx(ctx context.Context, br *bitReader, hdr *codestreamHeader, level uint8, opts DecodeOptions) (bool, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return false, err
	}
	pfh, err := readFrameHeader(br, hdr, true)
	if err != nil {
		if opts.AllowPartialFiles {
			return true, nil
		}
		return false, err
	}
	prevHdr := *hdr
	prevHdr.width = hdr.preview.Width
	prevHdr.height = hdr.preview.Height
	if opts.StrictLevel {
		var prevInvis uint64
		if err := validateStrictFrameLevel(&prevHdr, pfh, level, &prevInvis); err != nil {
			return false, err
		}
	}
	_, _, nSec, err := checkFrameLimits(opts.Limits, &prevHdr, pfh)
	if err != nil {
		return false, err
	}
	ptoc, err := readFrameTOCExCtx(ctx, br, nSec, opts.AllowPartialFiles, opts.Limits)
	if err != nil {
		if opts.AllowPartialFiles && canStopPartialOnErr(ctx, err) {
			return true, nil
		}
		return false, err
	}
	avail := len(br.data) - br.byteOffset()
	if uint64(avail) < ptoc.totalLen {
		if opts.AllowPartialFiles {
			return true, nil
		}
		return false, formatErr("toc", "preview frame payload truncated")
	}
	if _, err := br.readBytesAligned(int(ptoc.totalLen)); err != nil {
		return false, err
	}
	return false, nil
}

// durationToAnimTicks 将目标播放时间转换为动画时间基下的向下取整tick数并避免64位溢出
// 入参: target 目标播放时长, anim 动画时间基头
// 返回: uint64 对应动画tick计数
func durationToAnimTicks(target time.Duration, anim AnimationHeader) uint64 {
	if target <= 0 {
		return 0
	}
	tpsNum := uint64(anim.TPSNumerator)
	tpsDen := uint64(anim.TPSDenominator)
	if tpsNum == 0 {
		tpsNum = 1
	}
	if tpsDen == 0 {
		tpsDen = 1
	}
	hi, lo := bits.Mul64(uint64(target), tpsNum)
	den := tpsDen * uint64(time.Second)
	if hi >= den {
		return math.MaxUint64
	}
	q, _ := bits.Div64(hi, lo, den)
	return q
}

// resolveDecodeCrop 将输出坐标系裁剪矩形规范化并与画布求交，同时映射出原始编码坐标系ROI
// 入参: rect 输出坐标系裁剪矩形（空矩形表示不裁剪）, hdr 码流头配置, opts 解码选项
// 返回: *image.Rectangle 规范化后的输出裁剪矩形, *image.Rectangle 原始编码坐标系ROI（Uncoalesced模式为nil）, error 区域与画布不相交时返回错误
func resolveDecodeCrop(rect image.Rectangle, hdr *codestreamHeader, opts DecodeOptions) (*image.Rectangle, *image.Rectangle, error) {
	if rect.Empty() {
		return nil, nil, nil
	}
	if opts.Uncoalesced {
		out := rect
		return &out, nil, nil
	}
	outW, outH := int(hdr.width), int(hdr.height)
	if !opts.KeepOrientation {
		outW, outH = hdr.orientedSize()
	}
	out := rect.Intersect(image.Rect(0, 0, outW, outH))
	if out.Empty() {
		return nil, nil, formatErr("decoder", "region outside image bounds")
	}
	raw := out
	if !opts.KeepOrientation && hdr.orientation > OrientationIdentity {
		raw = invertOrientationRect(out, int(hdr.width), int(hdr.height), hdr.orientation)
	}
	return &out, &raw, nil
}

// validateStrictCodestreamLevel 按ISO/IEC 18181-3严格校验码流头是否满足声明的Level 5或Level 10上限
// 入参: hdr 已解析的码流头, level 容器声明的档次（0视为默认Level 5）
// 返回: error 超出档次规范上限时返回格式错误
func validateStrictCodestreamLevel(hdr *codestreamHeader, level uint8) error {
	if level == 0 {
		level = 5
	}
	if level != 5 && level != 10 {
		return formatErrf("decoder", "unsupported codestream level %d", level)
	}
	if _, err := resolveCodestreamLevel(hdr, level); err != nil {
		return formatErrf("decoder", "codestream header exceeds Level %d limits", level)
	}
	return nil
}

// validateStrictFrameLevel 按ISO/IEC 18181-3严格校验单帧尺寸、分组、Pass、LF层级、帧率与连续不可见像素上限
// 入参: hdr 码流头配置, fh 当前帧头, level 生效档次（5或10）, invisPixels 连续零时长不可见帧累计像素指针
// 返回: error 超出档次规范上限时返回格式错误
func validateStrictFrameLevel(hdr *codestreamHeader, fh *frameHeader, level uint8, invisPixels *uint64) error {
	if level == 0 {
		level = 5
	}
	hi, pix := bits.Mul64(uint64(fh.width), uint64(fh.height))
	if level == 5 {
		if hi != 0 || fh.width > 1<<18 || fh.height > 1<<18 || pix > 1<<28 {
			return formatErr("decoder", "frame dimensions exceed Level 5 limits")
		}
		if fh.groupSizeShift > 1 || fh.lfLevel > 2 || fh.passes.NumPasses > 4 || len(fh.name) > 1071 {
			return formatErr("decoder", "frame parameters exceed Level 5 limits")
		}
		if hdr.haveAnimation && fh.duration > 0 && frameDurationExceedsLevel5(fh.duration, hdr.animation) {
			return formatErr("decoder", "animation frame rate exceeds Level 5 limits")
		}
		if fh.normalFrame && fh.duration == 0 && !fh.isLast {
			next, carry := bits.Add64(*invisPixels, pix, 0)
			if carry != 0 || next > 1<<28 {
				return formatErr("decoder", "consecutive invisible frame pixels exceed Level 5 limits")
			}
			*invisPixels = next
		} else if fh.normalFrame {
			*invisPixels = 0
		}
		return nil
	}
	if level == 10 {
		if hi != 0 || fh.width > 1<<30 || fh.height > 1<<30 || pix > 1<<40 {
			return formatErr("decoder", "frame dimensions exceed Level 10 limits")
		}
		if fh.groupSizeShift > 3 || fh.lfLevel > 4 || fh.passes.NumPasses > 11 {
			return formatErr("decoder", "frame parameters exceed Level 10 limits")
		}
		return nil
	}
	return formatErrf("decoder", "unsupported codestream level %d", level)
}

// scaleFrameIndexTicksRem 将jxli累计tick数换算为动画时间基tick并返回是否含非零截断余数
// 入参: idxTicks jxli累计tick数, fi 帧索引结构, anim 动画时间基头
// 返回: uint64 向下取整的动画tick数, bool 换算是否存在非零余数
func scaleFrameIndexTicksRem(idxTicks uint64, fi *FrameIndex, anim AnimationHeader) (uint64, bool) {
	if idxTicks == 0 || fi == nil {
		return 0, false
	}
	tpsNum := uint64(anim.TPSNumerator)
	tpsDen := uint64(anim.TPSDenominator)
	if tpsNum == 0 {
		tpsNum = 1
	}
	if tpsDen == 0 {
		tpsDen = 1
	}
	if uint64(fi.TNum) == tpsDen && uint64(fi.TDen) == tpsNum {
		return idxTicks, false
	}
	numScale := uint64(fi.TNum) * tpsNum
	denScale := uint64(fi.TDen) * tpsDen
	if denScale == 0 {
		return 0, false
	}
	hi, lo := bits.Mul64(idxTicks, numScale)
	if hi >= denScale {
		return math.MaxUint64, false
	}
	q, rem := bits.Div64(hi, lo, denScale)
	return q, rem != 0
}

// findBestFrameIndexEntry 按ISO/IEC 18181-2前瞻帧索引语义查找不大于目标帧序号的最近关键帧码流偏移与累计tick
// 入参: pc 容器解析结果, start 码流首帧起始字节偏移, hdr 码流头配置, frameIdx 0起始目标可见帧序号
// 返回: int 最佳关键帧字节偏移, int 对应可见帧序号, uint64 对应累计动画tick数, bool 是否命中有效索引条目
func findBestFrameIndexEntry(pc *parsedContainer, start int, hdr *codestreamHeader, frameIdx int) (int, int, uint64, bool) {
	if pc == nil || pc.frameIndex == nil || len(pc.frameIndex.Entries) == 0 {
		return 0, 0, 0, false
	}
	var absOff uint64
	var absFrame uint64
	var absIdxTicks uint64
	var bestOff uint64
	var bestFrame uint64
	var bestIdxTicks uint64
	found := false
	for _, e := range pc.frameIndex.Entries {
		var carry uint64
		absOff, carry = bits.Add64(absOff, e.OffsetDelta, 0)
		if carry != 0 {
			break
		}
		if absFrame > uint64(frameIdx) {
			break
		}
		csLen := uint64(len(pc.codestream))
		if pc.source != nil {
			csLen = uint64(pc.source.length())
		}
		if absOff >= uint64(start) && absOff < csLen {
			bestOff = absOff
			bestFrame = absFrame
			bestIdxTicks = absIdxTicks
			found = true
		}
		absFrame, carry = bits.Add64(absFrame, e.FrameCount, 0)
		if carry != 0 {
			break
		}
		absIdxTicks, carry = bits.Add64(absIdxTicks, e.Duration, 0)
		if carry != 0 {
			break
		}
	}
	if !found {
		return 0, 0, 0, false
	}
	var animTicks uint64
	if hdr != nil && hdr.haveAnimation {
		var hasRem bool
		animTicks, hasRem = scaleFrameIndexTicksRem(bestIdxTicks, pc.frameIndex, hdr.animation)
		if hasRem {
			return 0, 0, 0, false
		}
	}
	return int(bestOff), int(bestFrame), animTicks, true
}

// findBestFrameIndexEntryByTime 按jxli帧索引查找时间起点不晚于目标tick的最近关键帧偏移、帧序号与累计tick
// 入参: pc 容器解析结果, start 码流首帧起始字节偏移, hdr 码流头配置, targetTicks 动画时间基下的目标tick
// 返回: int 最佳关键帧字节偏移, int 对应可见帧序号, uint64 对应累计动画tick数, bool 是否命中有效索引条目
func findBestFrameIndexEntryByTime(pc *parsedContainer, start int, hdr *codestreamHeader, targetTicks uint64) (int, int, uint64, bool) {
	if pc == nil || pc.frameIndex == nil || len(pc.frameIndex.Entries) == 0 || hdr == nil || !hdr.haveAnimation {
		return 0, 0, 0, false
	}
	var absOff uint64
	var absFrame uint64
	var absIdxTicks uint64
	var bestOff uint64
	var bestFrame uint64
	var bestTicks uint64
	found := false
	for _, e := range pc.frameIndex.Entries {
		var carry uint64
		absOff, carry = bits.Add64(absOff, e.OffsetDelta, 0)
		if carry != 0 {
			break
		}
		curAnimTicks, hasRem := scaleFrameIndexTicksRem(absIdxTicks, pc.frameIndex, hdr.animation)
		upperTicks := curAnimTicks
		if hasRem && upperTicks < math.MaxUint64 {
			upperTicks++
		}
		if upperTicks > targetTicks {
			break
		}
		csLen := uint64(len(pc.codestream))
		if pc.source != nil {
			csLen = uint64(pc.source.length())
		}
		if !hasRem && absOff >= uint64(start) && absOff < csLen {
			bestOff = absOff
			bestFrame = absFrame
			bestTicks = curAnimTicks
			found = true
		}
		absFrame, carry = bits.Add64(absFrame, e.FrameCount, 0)
		if carry != 0 {
			break
		}
		absIdxTicks, carry = bits.Add64(absIdxTicks, e.Duration, 0)
		if carry != 0 {
			break
		}
	}
	if !found {
		return 0, 0, 0, false
	}
	return int(bestOff), int(bestFrame), bestTicks, true
}

// configFromHeader 根据码流头与解码选项构建标准库image.Config摘要
// 入参: hdr 已解析的码流头, opts 解码选项
// 返回: image.Config 图像配置
func configFromHeader(hdr *codestreamHeader, opts DecodeOptions) image.Config {
	w, h := int(hdr.width), int(hdr.height)
	if !opts.KeepOrientation && !opts.Uncoalesced {
		w, h = hdr.orientedSize()
	}
	if !opts.Crop.Empty() {
		if outROI, _, err := resolveDecodeCrop(opts.Crop, hdr, opts); err == nil && outROI != nil {
			w, h = outROI.Dx(), outROI.Dy()
		}
	}
	var cm color.Model
	alphaIdx := -1
	blackIdx := -1
	var premul bool
	for i, ec := range hdr.extraChannels {
		if ec.Type == ExtraChannelAlpha && alphaIdx < 0 {
			alphaIdx = i
			premul = ec.AlphaAssociated
		} else if ec.Type == ExtraChannelBlack && blackIdx < 0 {
			blackIdx = i
		}
	}
	if opts.UnpremultiplyAlpha {
		premul = false
	}
	outCS := hdr.colorEncoding.ColorSpace
	hasBlack := blackIdx >= 0
	if len(opts.OutputICCProfile) > 0 {
		outSpace := iccOutputColorSpace(opts.OutputICCProfile)
		if outSpace == "GRAY" {
			outCS = ColorSpaceGray
			hasBlack = false
		} else if outSpace == "CMYK" {
			outCS = ColorSpaceRGB
			hasBlack = true
		} else {
			outCS = ColorSpaceRGB
			hasBlack = false
		}
	} else if opts.OutputColorEncoding != nil {
		outCS = opts.OutputColorEncoding.ColorSpace
		hasBlack = false
	}
	highDepth := hdr.bitDepth.FloatSample || hdr.bitDepth.BitsPerSample > 8
	if alphaIdx >= 0 && (hdr.extraChannels[alphaIdx].BitDepth.FloatSample || hdr.extraChannels[alphaIdx].BitDepth.BitsPerSample > 8) {
		highDepth = true
	}
	if hasBlack && blackIdx >= 0 && (hdr.extraChannels[blackIdx].BitDepth.FloatSample || hdr.extraChannels[blackIdx].BitDepth.BitsPerSample > 8) {
		highDepth = true
	}
	switch {
	case outCS == ColorSpaceGray && alphaIdx < 0:
		if highDepth {
			cm = color.Gray16Model
		} else {
			cm = color.GrayModel
		}
	case outCS != ColorSpaceGray && hasBlack:
		if alphaIdx < 0 && !highDepth {
			cm = color.CMYKModel
		} else if highDepth {
			if premul {
				cm = color.RGBA64Model
			} else {
				cm = color.NRGBA64Model
			}
		} else {
			if premul {
				cm = color.RGBAModel
			} else {
				cm = color.NRGBAModel
			}
		}
	case highDepth:
		if premul {
			cm = color.RGBA64Model
		} else {
			cm = color.NRGBA64Model
		}
	default:
		if premul {
			cm = color.RGBAModel
		} else {
			cm = color.NRGBAModel
		}
	}
	return image.Config{
		ColorModel: cm,
		Width:      w,
		Height:     h,
	}
}

// cropRaster 从完整光栅图像中裁剪指定矩形区域并返回新Raster
// 入参: src 源光栅图像, rect 输出坐标系中的裁剪矩形
// 返回: *Raster 裁剪后的光栅图像
func cropRaster(src *Raster, rect image.Rectangle) *Raster {
	if rect.Min.X == 0 && rect.Min.Y == 0 && rect.Dx() == src.Width && rect.Dy() == src.Height {
		return src
	}
	rw, rh := rect.Dx(), rect.Dy()
	var planes [][]float32
	if len(src.Planes) > 0 {
		planes = make([][]float32, len(src.Planes))
		for c, p := range src.Planes {
			dst := make([]float32, rw*rh)
			for y := range rh {
				sOff := (rect.Min.Y+y)*src.Width + rect.Min.X
				copy(dst[y*rw:(y+1)*rw], p[sOff:sOff+rw])
			}
			planes[c] = dst
		}
	}
	var intPlanes [][]int32
	if len(src.IntPlanes) > 0 && (len(src.Planes) == 0 || len(src.IntPlanes) == len(src.Planes)) {
		intPlanes = make([][]int32, len(src.IntPlanes))
		for c, p := range src.IntPlanes {
			dst := make([]int32, rw*rh)
			for y := range rh {
				sOff := (rect.Min.Y+y)*src.Width + rect.Min.X
				copy(dst[y*rw:(y+1)*rw], p[sOff:sOff+rw])
			}
			intPlanes[c] = dst
		}
	}
	return &Raster{
		Width:              rw,
		Height:             rh,
		ColorChannels:      src.ColorChannels,
		BitDepth:           src.BitDepth,
		ColorEncoding:      src.ColorEncoding,
		ICCProfile:         append([]byte(nil), src.ICCProfile...),
		ToneMapping:        src.ToneMapping,
		OpsinInverseMatrix: src.OpsinInverseMatrix,
		ExtraChannels:      append([]ExtraChannelInfo(nil), src.ExtraChannels...),
		Planes:             planes,
		IntPlanes:          intPlanes,
	}
}

// decodeCodestreamFramesStream 按序遍历码流中的所有帧、解码可见帧并通过回调流式输出
// 入参: ctx 用于取消控制的Context, data 帧区原始字节数据, hdr 码流头配置, level 容器声明档次（0表示默认5）, opts 解码选项, needImage 是否同步生成image.Image, alreadyPastPreview data是否已跳过内嵌预览帧, requireKeyframe 首帧是否必须为独立关键帧, startVisIdx 起始可见帧序号（用于jxli跳转同步噪声种子）, roi 可选原始编码坐标系裁剪区域, outROI 可选输出坐标系裁剪区域, fn 可见帧输出回调函数
// 返回: error 解码错误或回调函数返回的错误
func decodeCodestreamFramesStream(ctx context.Context, data []byte, hdr *codestreamHeader, level uint8, opts DecodeOptions, needImage, alreadyPastPreview, requireKeyframe bool, startVisIdx uint64, roi, outROI *image.Rectangle, fn func(Frame) error) error {
	if level == 0 {
		level = 5
	}
	br := newBitReader(data)
	var initInvis uint64
	if hdr.havePreview && !alreadyPastPreview {
		truncated, err := skipPreviewFrameCtx(ctx, br, hdr, level, opts)
		if err != nil {
			return err
		}
		if truncated {
			return nil
		}
		initInvis = 1
	}
	st := decodeSessionState{
		visFrameIdx:   startVisIdx,
		invisFrameIdx: initInvis,
		fromIndexSeek: requireKeyframe,
		strictLevel:   level,
	}
	emitted := 0
	firstFrame := true
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		fh, err := readFrameHeader(br, hdr, false)
		if err != nil {
			if opts.AllowPartialFiles && emitted > 0 && canStopPartialOnErr(ctx, err) {
				return nil
			}
			return err
		}
		if firstFrame && requireKeyframe && !isIndependentKeyframe(fh) {
			return formatErr("decoder", "indexed frame is not an independent keyframe")
		}
		firstFrame = false
		if opts.StrictLevel {
			if err := validateStrictFrameLevel(hdr, fh, st.strictLevel, &st.invisPixels); err != nil {
				return err
			}
		}
		numGroups, numLFGroups, numSections, err := checkFrameLimits(opts.Limits, hdr, fh)
		if err != nil {
			return err
		}
		toc, err := readFrameTOCExCtx(ctx, br, numSections, opts.AllowPartialFiles, opts.Limits)
		if err != nil {
			if opts.AllowPartialFiles && emitted > 0 && canStopPartialOnErr(ctx, err) {
				return nil
			}
			return err
		}
		var payload []byte
		avail := len(br.data) - br.byteOffset()
		if opts.AllowPartialFiles && uint64(avail) < toc.totalLen {
			if opts.Warning != nil {
				opts.Warning(Diagnostic{Offset: int64(br.byteOffset()), Message: "truncated frame payload, decoding available partial sections"})
			}
			payload, err = br.readBytesAligned(max(0, avail))
		} else {
			payload, err = br.readBytesAligned(int(toc.totalLen))
		}
		if err != nil {
			return err
		}
		partialAtEnd := opts.AllowPartialFiles && br.remainingBits() <= 0
		decodeFH := fh
		if partialAtEnd && fh.normalFrame && !fh.isLast && fh.duration == 0 && emitted == 0 {
			cp := *fh
			cp.isLast = true
			decodeFH = &cp
		}
		isNormVisible := decodeFH.normalFrame && (decodeFH.duration > 0 || decodeFH.isLast)
		if isNormVisible {
			st.visFrameIdx++
			st.invisFrameIdx = 0
		} else {
			st.invisFrameIdx++
		}
		shouldEmit := decodeFH.normalFrame && (opts.Uncoalesced || decodeFH.duration > 0 || decodeFH.isLast)
		frameROI := roi
		if !decodeFH.isLast || decodeFH.lfLevel > 0 {
			frameROI = nil
		}
		raster, err := decodeSingleFrame(ctx, payload, decodeFH, toc, numGroups, numLFGroups, numSections, hdr, &st, opts, frameROI, outROI)
		if err != nil {
			if opts.AllowPartialFiles && emitted > 0 && canStopPartialOnErr(ctx, err) {
				return nil
			}
			return err
		}
		if shouldEmit && raster != nil {
			var img image.Image
			if needImage {
				img = rasterToImage(raster, hdr, opts, false)
			}
			if err := fn(Frame{
				Raster:          raster,
				Image:           img,
				Duration:        fh.duration,
				Timecode:        fh.timecode,
				Name:            fh.name,
				Blend:           fh.blendingInfo,
				ECBlend:         append([]BlendingInfo(nil), fh.ecBlendingInfo...),
				SaveAsReference: fh.saveAsReference,
				X0:              int(fh.x0),
				Y0:              int(fh.y0),
			}); err != nil {
				return err
			}
			emitted++
		}
		if fh.isLast || partialAtEnd {
			break
		}
	}
	return nil
}

// isIndependentKeyframe 判断帧头是否完全独立且不依赖任何前序主色或扩展通道参考帧
// 入参: fh 待判定的帧头配置
// 返回: bool 该帧是否可作为jxli跳转目标独立关键帧
func isIndependentKeyframe(fh *frameHeader) bool {
	if !fh.resetsCanvas || fh.flags&(FlagPatches|FlagUseLFFrame) != 0 {
		return false
	}
	for _, ebi := range fh.ecBlendingInfo {
		if ebi.Mode != BlendReplace {
			return false
		}
	}
	return true
}

// canStopPartialOnErr 判断在AllowPartialFiles模式下遇错是否允许将已产出帧作为截断终点而非向上传播错误
// 入参: ctx 当前解码Context, err 触发的错误对象
// 返回: bool 是否允许忽略后续截断错误正常结束
func canStopPartialOnErr(ctx context.Context, err error) bool {
	if ctx.Err() != nil || errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) || errors.Is(err, ErrLimit) {
		return false
	}
	return true
}

// resolveMaxPasses 根据MaxPasses与Downsampling选项计算当前帧应解码的最大Pass数量
// 入参: fh 帧头配置, opts 解码选项, isVarDCT 当前帧是否为VarDCT模式
// 返回: int 应解码的Pass数量（0表示仅保留LF/DC数据）
func resolveMaxPasses(fh *frameHeader, opts DecodeOptions, isVarDCT bool) int {
	maxPasses := int(fh.passes.NumPasses)
	if opts.MaxPasses > 0 && opts.MaxPasses < maxPasses {
		maxPasses = opts.MaxPasses
	}
	if opts.Downsampling > 1 && maxPasses > 0 {
		hasDS8 := false
		firstMatch := -1
		for i := range int(fh.passes.NumDS) {
			ds := fh.passes.Downsample[i]
			if ds >= 8 {
				hasDS8 = true
			}
			if ds <= opts.Downsampling && firstMatch < 0 {
				firstMatch = i
			}
		}
		if isVarDCT && opts.Downsampling >= 8 && !hasDS8 {
			maxPasses = 0
		} else if firstMatch >= 0 {
			tp := int(fh.passes.LastPass[firstMatch]) + 1
			if tp < maxPasses {
				maxPasses = tp
			}
		}
	}
	return maxPasses
}

// readVarDCTHFGlobal 在上下文取消与内存预算约束下解析VarDCT帧HFGlobal段中的反量化矩阵、高频预设数量与各Pass高频参数
// 入参: ctx 用于取消控制的上下文, br HFGlobal位读取器, vd VarDCT帧数据结构, globalTree 全局元自适应树, fh 帧头配置, numGroups 分组总数, numLFGroups LF分组总数, limits 资源上限配置
// 返回: error 取消、超限或解析错误
func readVarDCTHFGlobal(ctx context.Context, br *bitReader, vd *vardctFrameData, globalTree *maTree, fh *frameHeader, numGroups, numLFGroups int, limits Limits) error {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return err
	}
	dm, err := readDequantMatricesCtx(ctx, br, globalTree, numLFGroups, limits)
	if err != nil {
		return err
	}
	vd.dequant = dm
	npBits := int(ceilLog2(uint32(numGroups)))
	npVal, err := br.readBits(npBits)
	if err != nil {
		return err
	}
	vd.numPresets = int(npVal) + 1
	if vd.numPresets > numGroups {
		return formatErr("vardct", "invalid HF preset count")
	}
	vd.hfPasses = make([]hfPassData, fh.passes.NumPasses)
	var hfMem uint64
	for p := range int(fh.passes.NumPasses) {
		var passMem uint64
		vd.hfPasses[p], passMem, err = readHFPass(ctx, br, vd.numPresets, vd.bctx.numBlockCtx, limits, hfMem)
		if err != nil {
			for q := range p {
				if vd.hfPasses[q].ed != nil {
					vd.hfPasses[q].ed.release()
					vd.hfPasses[q].ed = nil
				}
			}
			return err
		}
		hfMem += passMem
	}
	return nil
}

// decodeSingleFrame 解码单个JXL帧的VarDCT或Modular载荷，执行恢复滤波、上采样、特效渲染、色彩转换与画布混合
// 入参: ctx 用于取消控制的Context, payload 当前帧TOC之后的分段载荷字节, fh 帧头配置, toc 帧TOC目录, numGroups 分组总数, numLFGroups LF分组总数, numSections TOC分段总数, hdr 码流头配置, st 多帧解码会话状态, opts 解码选项, roi 可选原始编码坐标系裁剪区域, outROI 可选输出坐标系裁剪区域
// 返回: *Raster 可见帧解码生成的光栅图像（不可见帧或参考帧返回nil）, error 解码或格式错误
func decodeSingleFrame(
	ctx context.Context,
	payload []byte,
	fh *frameHeader,
	toc *frameTOC,
	numGroups, numLFGroups, numSections int,
	hdr *codestreamHeader,
	st *decodeSessionState,
	opts DecodeOptions,
	roi *image.Rectangle,
	outROI *image.Rectangle,
) (*Raster, error) {
	return decodeSingleFrameWithSource(ctx, payload, nil, 0, fh, toc, numGroups, numLFGroups, numSections, hdr, st, opts, roi, outROI)
}

// decodeFirstFrameImage 解码首个可见帧并优先通过单趟融合流水线直接输出标准库image.Image，避免多余整帧内存分配
// 入参: ctx 用于取消控制的Context, data 帧起始处码流字节切片, hdr 码流头配置, level 码流档次, opts 解码选项
// 返回: image.Image 首个可见帧图像, error 解码错误
func decodeFirstFrameImage(ctx context.Context, data []byte, hdr *codestreamHeader, level uint8, opts DecodeOptions) (image.Image, error) {
	if level == 0 {
		level = 5
	}
	br := newBitReader(data)
	var initInvis uint64
	if hdr.havePreview {
		truncated, err := skipPreviewFrameCtx(ctx, br, hdr, level, opts)
		if err != nil {
			return nil, err
		}
		if truncated {
			return nil, formatErr("decoder", "codestream produced no visible frames")
		}
		initInvis = 1
	}
	st := decodeSessionState{
		invisFrameIdx: initInvis,
		strictLevel:   level,
	}
	for {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		fh, err := readFrameHeader(br, hdr, false)
		if err != nil {
			return nil, err
		}
		if opts.StrictLevel {
			if err := validateStrictFrameLevel(hdr, fh, st.strictLevel, &st.invisPixels); err != nil {
				return nil, err
			}
		}
		numGroups, numLFGroups, numSections, err := checkFrameLimits(opts.Limits, hdr, fh)
		if err != nil {
			return nil, err
		}
		toc, err := readFrameTOCExCtx(ctx, br, numSections, opts.AllowPartialFiles, opts.Limits)
		if err != nil {
			return nil, err
		}
		var payload []byte
		avail := len(br.data) - br.byteOffset()
		if opts.AllowPartialFiles && uint64(avail) < toc.totalLen {
			if opts.Warning != nil {
				opts.Warning(Diagnostic{Offset: int64(br.byteOffset()), Message: "truncated frame payload, decoding available partial sections"})
			}
			payload, err = br.readBytesAligned(max(0, avail))
		} else {
			payload, err = br.readBytesAligned(int(toc.totalLen))
		}
		if err != nil {
			return nil, err
		}
		partialAtEnd := opts.AllowPartialFiles && br.remainingBits() <= 0
		decodeFH := fh
		if partialAtEnd && fh.normalFrame && !fh.isLast && fh.duration == 0 {
			cp := *fh
			cp.isLast = true
			decodeFH = &cp
		}
		isNormVisible := decodeFH.normalFrame && (decodeFH.duration > 0 || decodeFH.isLast)
		if isNormVisible {
			st.visFrameIdx++
			st.invisFrameIdx = 0
		} else {
			st.invisFrameIdx++
		}
		shouldEmit := decodeFH.normalFrame && (opts.Uncoalesced || decodeFH.duration > 0 || decodeFH.isLast)
		var directImg image.Image
		var directPtr *image.Image
		if shouldEmit {
			directPtr = &directImg
		}
		raster, err := decodeSingleFrameCore(ctx, payload, nil, 0, decodeFH, toc, numGroups, numLFGroups, numSections, hdr, &st, opts, nil, nil, directPtr)
		if err != nil {
			return nil, err
		}
		if shouldEmit {
			if directImg != nil {
				return directImg, nil
			}
			if raster != nil {
				return rasterToImage(raster, hdr, opts, true), nil
			}
		}
		if fh.isLast || partialAtEnd {
			break
		}
	}
	return nil, formatErr("decoder", "codestream produced no visible frames")
}

// releaseUnescapedPoolBufs 仅将未被保留平面引用的池化临时浮点缓冲安全归还分桶对象池
// 入参: poolBufs 本帧借出的临时浮点缓冲列表, keep 需要逃逸返回给外部调用方的平面切片列表
func releaseUnescapedPoolBufs(poolBufs []*float32Buf, keep [][]float32) {
	for _, b := range poolBufs {
		if b == nil || len(b.data) == 0 {
			continue
		}
		ptr := &b.data[0]
		escaped := false
		for _, p := range keep {
			if len(p) > 0 && &p[0] == ptr {
				escaped = true
				break
			}
		}
		if !escaped {
			putFilterBuf(b)
		}
	}
}

// releaseUnescapedIntPoolBufs 仅将未被保留整数平面引用的池化临时int32缓冲安全归还分桶对象池
// 入参: poolBufs 本帧借出的临时整数缓冲列表, keep 需要逃逸返回给外部调用方的整数平面切片列表
func releaseUnescapedIntPoolBufs(poolBufs []*int32Buf, keep [][]int32) {
	for _, b := range poolBufs {
		if b == nil || len(b.data) == 0 {
			continue
		}
		ptr := &b.data[0]
		escaped := false
		for _, p := range keep {
			if len(p) > 0 && &p[0] == ptr {
				escaped = true
				break
			}
		}
		if !escaped {
			putModInt32Buf(b)
		}
	}
}

// preallocModularLFChannels 预分配所有低频分组待写入的Modular通道缓冲以避免多LF分组并发写竞态
// 入参: gmod 全局Modular图像
func preallocModularLFChannels(gmod *modularImage) {
	if gmod == nil {
		return
	}
	for i := gmod.nbMetaChannels; i < len(gmod.channels); i++ {
		ch := &gmod.channels[i]
		if !ch.decoded && ch.hshift >= 3 && ch.vshift >= 3 && ch.hshift <= 30 && ch.vshift <= 30 && ch.data == nil && ch.w > 0 && ch.h > 0 {
			allocModularChannel(gmod, ch, true)
		}
	}
}

// isModular8BitSRGBNoOpColor 判断无损8位RGB sRGB Modular帧在当前解码选项下是否无需任何浮点色彩空间转换
// 入参: hdr 码流头配置, opts 解码选项, srcPremul 是否为关联预乘Alpha
// 返回: bool 可由int32样本直接输出NRGBA8或RGBA8时返回true
func isModular8BitSRGBNoOpColor(hdr *codestreamHeader, opts DecodeOptions, srcPremul bool) bool {
	if !isStdSRGBEncoding(hdr.colorEncoding, TransferSRGB) {
		return false
	}
	if len(opts.OutputICCProfile) > 0 || opts.DisplayNits != 0 || opts.CMS != nil {
		return false
	}
	if opts.OutputColorEncoding == nil {
		return true
	}
	if srcPremul || hdr.toneMapping.IntensityTarget > 255.0 {
		return false
	}
	targetCE := *opts.OutputColorEncoding
	targetCE.WantICC = false
	if targetCE.ColorSpace == ColorSpaceRGB || targetCE.ColorSpace == ColorSpaceGray {
		if targetCE.WhitePoint == 0 {
			targetCE.WhitePoint = WhitePointD65
		}
		if targetCE.ColorSpace == ColorSpaceRGB && targetCE.Primaries == 0 {
			targetCE.Primaries = PrimariesSRGB
		}
		if !targetCE.HaveGamma && targetCE.TransferFunction == 0 {
			targetCE.TransferFunction = TransferSRGB
		}
	}
	return targetCE.ColorSpace == ColorSpaceRGB && isStdSRGBEncoding(targetCE, TransferSRGB)
}

// decodeSingleFrameWithSource 解码单个JXL帧的VarDCT或Modular载荷，支持内存切片或基于codestreamSource的稀疏分段按需读取
// 入参: ctx 用于取消控制的Context, payload 连续帧载荷切片（稀疏模式为nil）, src 可选稀疏码流源, payloadOff 帧载荷在src中的起始偏移, fh 帧头配置, toc 帧TOC目录, numGroups 分组总数, numLFGroups LF分组总数, numSections TOC分段总数, hdr 码流头配置, st 多帧解码会话状态, opts 解码选项, roi 可选原始编码坐标系裁剪区域, outROI 可选输出坐标系裁剪区域
// 返回: *Raster 可见帧解码生成的光栅图像（不可见帧或参考帧返回nil）, error 解码或格式错误
func decodeSingleFrameWithSource(
	ctx context.Context,
	payload []byte,
	src *codestreamSource,
	payloadOff int64,
	fh *frameHeader,
	toc *frameTOC,
	numGroups, numLFGroups, numSections int,
	hdr *codestreamHeader,
	st *decodeSessionState,
	opts DecodeOptions,
	roi *image.Rectangle,
	outROI *image.Rectangle,
) (*Raster, error) {
	return decodeSingleFrameCore(ctx, payload, src, payloadOff, fh, toc, numGroups, numLFGroups, numSections, hdr, st, opts, roi, outROI, nil)
}

// decodeSingleFrameCore 解码单个JXL帧并管理临时VarDCT浮点平面池化回收，支持在满足条件时单趟融合直出image.Image
// 入参: ctx 用于取消控制的Context, payload 连续帧载荷切片（稀疏模式为nil）, src 可选稀疏码流源, payloadOff 帧载荷在src中的起始偏移, fh 帧头配置, toc 帧TOC目录, numGroups 分组总数, numLFGroups LF分组总数, numSections TOC分段总数, hdr 码流头配置, st 多帧解码会话状态, opts 解码选项, roi 可选原始编码坐标系裁剪区域, outROI 可选输出坐标系裁剪区域, directImg 可选单趟直出图像接收指针
// 返回: res 可见帧解码生成的光栅图像, err 解码或格式错误
func decodeSingleFrameCore(
	ctx context.Context,
	payload []byte,
	src *codestreamSource,
	payloadOff int64,
	fh *frameHeader,
	toc *frameTOC,
	numGroups, numLFGroups, numSections int,
	hdr *codestreamHeader,
	st *decodeSessionState,
	opts DecodeOptions,
	roi *image.Rectangle,
	outROI *image.Rectangle,
	directImg *image.Image,
) (outRes *Raster, outErr error) {
	var poolBufStorage [16]*float32Buf
	poolBufs := poolBufStorage[:0]
	var gmod *modularImage
	defer func() {
		var keep [][]float32
		var keepInt [][]int32
		if outRes != nil {
			keep = outRes.Planes
			keepInt = outRes.IntPlanes
		}
		releaseUnescapedPoolBufs(poolBufs, keep)
		if gmod != nil {
			releaseUnescapedIntPoolBufs(gmod.poolBufs, keepInt)
			gmod.poolBufs = nil
		}
	}()
	codedW, codedH := fh.codedSize()
	payloadLen := uint64(len(payload))
	if payload == nil && src != nil {
		if src.length() > payloadOff {
			payloadLen = uint64(src.length() - payloadOff)
		} else {
			payloadLen = 0
		}
	}
	sectionAvailable := func(secIdx int) bool {
		off := toc.offsets[secIdx]
		sz := uint64(toc.sizes[secIdx])
		return off <= payloadLen && sz <= payloadLen-off
	}
	sectionReaderCtx := func(rctx context.Context, secIdx int) (*bitReader, error) {
		off := toc.offsets[secIdx]
		sz := uint64(toc.sizes[secIdx])
		if off > payloadLen {
			return newBitReader(nil), nil
		}
		end := min(payloadLen, off+sz)
		if payload != nil {
			return newBitReader(payload[off:end]), nil
		}
		buf, rerr := src.readRange(rctx, payloadOff+int64(off), int64(end-off), opts.Limits)
		if rerr != nil {
			return nil, rerr
		}
		return newBitReader(buf), nil
	}
	singleSection := numSections == 1
	var sharedBR *bitReader
	if singleSection {
		var rerr error
		sharedBR, rerr = sectionReaderCtx(ctx, 0)
		if rerr != nil {
			return nil, rerr
		}
	}
	getBR := func(secIdx int) (*bitReader, error) {
		if singleSection {
			return sharedBR, nil
		}
		return sectionReaderCtx(ctx, secIdx)
	}
	if !singleSection && !sectionAvailable(0) {
		return nil, formatErr("frame", "truncated LFGlobal section")
	}
	lfGlobalBR, err := getBR(0)
	if err != nil {
		return nil, err
	}
	var patches []patchEntry
	var splines *splinesData
	var noise noiseParams
	if fh.flags&FlagPatches != 0 {
		padW, padH := codedW, codedH
		if fh.encoding == EncodingVarDCT {
			padW = ((codedW + 7) / 8) * 8
			padH = ((codedH + 7) / 8) * 8
		}
		patches, err = decodePatchesCtx(ctx, lfGlobalBR, hdr, padW, padH, opts.Limits)
		if err != nil {
			return nil, err
		}
		if opts.StrictLevel && st.strictLevel == 5 {
			maxL5Patches := min(uint64(1<<16), uint64(1024)+uint64(padW)*uint64(padH)/4)
			if uint64(len(patches)) > maxL5Patches {
				return nil, formatErr("decoder", "patch count exceeds Level 5 limits")
			}
		}
	}
	if fh.flags&FlagSplines != 0 {
		splines, err = decodeSplinesCtx(ctx, lfGlobalBR, codedW, codedH, opts.Limits)
		if err != nil {
			return nil, err
		}
		if opts.StrictLevel && st.strictLevel == 5 {
			if len(splines.splines) > 10000 {
				return nil, formatErr("decoder", "spline count exceeds Level 5 limits")
			}
			var totalPts int
			for _, sp := range splines.splines {
				totalPts += len(sp.points)
				if totalPts > 1<<20 {
					return nil, formatErr("decoder", "spline point count exceeds Level 5 limits")
				}
			}
		}
	}
	if fh.flags&FlagNoise != 0 {
		noise, err = decodeNoiseParams(lfGlobalBR)
		if err != nil {
			return nil, err
		}
	}
	lfDequant, err := readLFChannelDequant(lfGlobalBR)
	if err != nil {
		return nil, err
	}
	baseCorrX := 0.0
	baseCorrB := 1.0
	var vd *vardctFrameData
	if fh.encoding == EncodingVarDCT {
		q, err := readQuantizer(lfGlobalBR)
		if err != nil {
			return nil, err
		}
		bctx, err := readBlockCtxMap(lfGlobalBR)
		if err != nil {
			return nil, err
		}
		corr, err := readLFChannelCorr(lfGlobalBR)
		if err != nil {
			return nil, err
		}
		baseCorrX = float64(corr.baseCorrX)
		baseCorrB = float64(corr.baseCorrB)
		vd = initVarDCTFrameData(fh, lfDequant, q, bctx, corr)
		defer vd.release()
	}
	if splines != nil {
		dequantizeSplines(splines, baseCorrX, baseCorrB)
	}
	hasGlobalTree, err := lfGlobalBR.readBool()
	if err != nil {
		return nil, err
	}
	var globalTree *maTree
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
		globalTree, err = decodeMATreeCtx(ctx, lfGlobalBR, int(maxNodes), opts.Limits)
		if err != nil {
			return nil, err
		}
		defer globalTree.release()
	}
	gmod = initGlobalModularImage(hdr, fh)
	gmod.usePool = true
	if err := decodeModularSubstreamCtx(ctx, lfGlobalBR, gmod, globalTree, 0, fh.groupDim(), false, opts.Limits); err != nil {
		return nil, err
	}
	if fh.flags&FlagUseLFFrame != 0 {
		if err := applyLFFrameToChannels(vd, gmod, fh, hdr, st); err != nil {
			return nil, err
		}
	}
	maxPasses := resolveMaxPasses(fh, opts, vd != nil)
	if opts.Downsampling > 1 {
		reqMinShift := min(3, bits.TrailingZeros32(opts.Downsampling))
		reqModPasses := requiredPassesForModular(fh, gmod, reqMinShift)
		if opts.MaxPasses > 0 && reqModPasses > opts.MaxPasses {
			reqModPasses = opts.MaxPasses
		}
		if reqModPasses > maxPasses {
			maxPasses = reqModPasses
		}
	}
	if singleSection {
		if vd != nil {
			if err := decodeVarDCTLFGroupCtx(ctx, sharedBR, vd, gmod, globalTree, fh, 0, numLFGroups, opts.Limits); err != nil {
				return nil, err
			}
			applyAdaptiveLFSmoothing(vd, fh)
			if maxPasses > 0 || len(gmod.channels) > 0 {
				if err := readVarDCTHFGlobal(ctx, sharedBR, vd, globalTree, fh, numGroups, numLFGroups, opts.Limits); err != nil {
					if !opts.AllowPartialFiles || errors.Is(err, ErrLimit) || ctx.Err() != nil {
						return nil, err
					}
				} else {
					if maxPasses > 0 {
						if err := decodeVarDCTPassGroup(sharedBR, vd, fh, 0, 0); err != nil && !opts.AllowPartialFiles {
							return nil, err
						}
					}
					if err := decodeModularGroupCtx(ctx, sharedBR, gmod, globalTree, fh, 0, 0, numGroups, numLFGroups, opts.Limits); err != nil && (!opts.AllowPartialFiles || errors.Is(err, ErrLimit) || ctx.Err() != nil) {
						return nil, err
					}
				}
			}
		} else {
			if err := decodeModularLFGroupCtx(ctx, sharedBR, gmod, globalTree, fh, 0, numLFGroups, opts.Limits); err != nil {
				if !opts.AllowPartialFiles || errors.Is(err, ErrLimit) || ctx.Err() != nil {
					return nil, err
				}
			} else if maxPasses > 0 {
				if err := decodeModularGroupCtx(ctx, sharedBR, gmod, globalTree, fh, 0, 0, numGroups, numLFGroups, opts.Limits); err != nil && (!opts.AllowPartialFiles || errors.Is(err, ErrLimit) || ctx.Err() != nil) {
					return nil, err
				}
			}
		}
	} else {
		gd := fh.groupDim()
		gxCount := (codedW + gd - 1) / gd
		gyCount := (codedH + gd - 1) / gd
		lfgd := gd * 8
		lfgxCount := (codedW + lfgd - 1) / lfgd
		lfgyCount := (codedH + lfgd - 1) / lfgd
		useROIFilter := false
		var gx0, gx1, gy0, gy1 int
		var lfgx0, lfgx1, lfgy0, lfgy1 int
		allECReplace := true
		for _, ebi := range fh.ecBlendingInfo {
			if ebi.Mode != BlendReplace {
				allECReplace = false
				break
			}
		}
		if roi != nil && numGroups > 1 && fh.isLast && !fh.canReference && fh.frameType == FrameRegular && fh.lfLevel == 0 && fh.x0 == 0 && fh.y0 == 0 && fh.width == hdr.width && fh.height == hdr.height && fh.blendingInfo.Mode == BlendReplace && allECReplace {
			hasGlobalDep := false
			for _, tr := range gmod.transforms {
				if tr.id == modTransformSqueeze || (tr.id == modTransformPalette && (tr.nbDeltas > 0 || tr.dPred != 0)) {
					hasGlobalDep = true
					break
				}
			}
			if !hasGlobalDep {
				maxUp := int(fh.upsampling)
				for e, ec := range hdr.extraChannels {
					f := int(fh.ecUpsampling[e]) << ec.DimShift
					if f > maxUp {
						maxUp = f
					}
				}
				pad := 16 * maxUp
				up := int(fh.upsampling)
				rx0 := max(0, (roi.Min.X-pad)/up)
				ry0 := max(0, (roi.Min.Y-pad)/up)
				rx1 := min(codedW, (roi.Max.X+pad+up-1)/up)
				ry1 := min(codedH, (roi.Max.Y+pad+up-1)/up)
				gx0 = rx0 / gd
				gx1 = min(gxCount-1, max(gx0, (rx1-1)/gd))
				gy0 = ry0 / gd
				gy1 = min(gyCount-1, max(gy0, (ry1-1)/gd))
				lfgx0 = max(0, (rx0-16)/lfgd)
				lfgx1 = min(lfgxCount-1, max(lfgx0, (min(codedW, rx1+16)-1)/lfgd))
				lfgy0 = max(0, (ry0-16)/lfgd)
				lfgy1 = min(lfgyCount-1, max(lfgy0, (min(codedH, ry1+16)-1)/lfgd))
				useROIFilter = true
			}
		}
		if numLFGroups > 1 {
			preallocModularLFChannels(gmod)
		}
		if err := runWorkers(ctx, opts.Workers, numLFGroups, func(runCtx context.Context, lfg int) error {
			if err := runCtx.Err(); err != nil {
				return err
			}
			if useROIFilter && numLFGroups > 1 {
				lfgx := lfg % lfgxCount
				lfgy := lfg / lfgxCount
				if lfgx < lfgx0 || lfgx > lfgx1 || lfgy < lfgy0 || lfgy > lfgy1 {
					return nil
				}
			}
			if !sectionAvailable(1 + lfg) {
				if opts.AllowPartialFiles {
					return nil
				}
				return formatErr("frame", "truncated LF group section")
			}
			lbr, berr := sectionReaderCtx(runCtx, 1+lfg)
			if berr != nil {
				return berr
			}
			if vd != nil {
				if err := decodeVarDCTLFGroupCtx(runCtx, lbr, vd, gmod, globalTree, fh, lfg, numLFGroups, opts.Limits); err != nil {
					if opts.AllowPartialFiles && !errors.Is(err, ErrLimit) && runCtx.Err() == nil {
						return nil
					}
					return err
				}
				return nil
			}
			if err := decodeModularLFGroupCtx(runCtx, lbr, gmod, globalTree, fh, lfg, numLFGroups, opts.Limits); err != nil {
				if opts.AllowPartialFiles && !errors.Is(err, ErrLimit) && runCtx.Err() == nil {
					return nil
				}
				return err
			}
			return nil
		}); err != nil {
			return nil, err
		}
		for i := gmod.nbMetaChannels; i < len(gmod.channels); i++ {
			if gmod.channels[i].hshift >= 3 && gmod.channels[i].vshift >= 3 {
				if gmod.channels[i].data == nil {
					allocModularChannel(gmod, &gmod.channels[i], true)
				}
				gmod.channels[i].decoded = true
			}
		}
		hfReady := true
		if vd != nil {
			applyAdaptiveLFSmoothing(vd, fh)
			if maxPasses > 0 {
				if !sectionAvailable(1 + numLFGroups) {
					if !opts.AllowPartialFiles {
						return nil, formatErr("frame", "truncated HFGlobal section")
					}
					hfReady = false
				} else if hfBR, berr := getBR(1 + numLFGroups); berr != nil {
					return nil, berr
				} else if err := readVarDCTHFGlobal(ctx, hfBR, vd, globalTree, fh, numGroups, numLFGroups, opts.Limits); err != nil {
					if !opts.AllowPartialFiles || errors.Is(err, ErrLimit) || ctx.Err() != nil {
						return nil, err
					}
					hfReady = false
				}
			}
		}
		for i := gmod.nbMetaChannels; i < len(gmod.channels); i++ {
			if !gmod.channels[i].decoded && gmod.channels[i].data == nil {
				allocModularChannel(gmod, &gmod.channels[i], true)
			}
		}
		for p := range maxPasses {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			passBase := 2 + numLFGroups + p*numGroups
			if err := runWorkers(ctx, opts.Workers, numGroups, func(runCtx context.Context, g int) error {
				if err := runCtx.Err(); err != nil {
					return err
				}
				if useROIFilter {
					gx := g % gxCount
					gy := g / gxCount
					if gx < gx0 || gx > gx1 || gy < gy0 || gy > gy1 {
						return nil
					}
				}
				if !sectionAvailable(passBase + g) {
					if opts.AllowPartialFiles {
						return nil
					}
					return formatErr("frame", "truncated pass group section")
				}
				pbr, berr := sectionReaderCtx(runCtx, passBase+g)
				if berr != nil {
					return berr
				}
				if vd != nil && hfReady {
					if err := decodeVarDCTPassGroup(pbr, vd, fh, p, g); err != nil {
						if opts.AllowPartialFiles {
							return nil
						}
						return err
					}
				}
				if err := decodeModularGroupCtx(runCtx, pbr, gmod, globalTree, fh, p, g, numGroups, numLFGroups, opts.Limits); err != nil && (!opts.AllowPartialFiles || errors.Is(err, ErrLimit) || runCtx.Err() != nil) {
					return err
				}
				return nil
			}); err != nil {
				return nil, err
			}
		}
	}
	for i := range gmod.channels {
		if gmod.channels[i].data == nil && gmod.channels[i].w > 0 && gmod.channels[i].h > 0 {
			allocModularChannel(gmod, &gmod.channels[i], true)
		}
	}
	if err := applyInverseTransforms(gmod); err != nil {
		return nil, err
	}
	numColor := hdr.colorChannels()
	if fh.doYCbCr || hdr.xybEncoded || vd != nil {
		numColor = 3
	}
	numExtra := len(hdr.extraChannels)
	planes := make([][]float32, numColor+numExtra)
	ws := make([]int, numColor+numExtra)
	hs := make([]int, numColor+numExtra)
	var rawIntPlanes [][]int32
	preserveInt := vd == nil && !hdr.xybEncoded && !fh.doYCbCr && !hdr.bitDepth.FloatSample &&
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
	if vd != nil {
		extraModStart = 0
	}
	var localRect image.Rectangle
	useLocalROI := false
	if roi != nil && !roi.Empty() && !opts.Uncoalesced && fh.isLast && !fh.canReference && fh.frameType == FrameRegular && fh.lfLevel == 0 &&
		fh.x0 == 0 && fh.y0 == 0 && fh.width == hdr.width && fh.height == hdr.height &&
		fh.upsampling == 1 && (!fh.doYCbCr || vd != nil || fh.jpegUpsampling == [3]uint8{}) && fh.flags&(FlagPatches|FlagSplines|FlagNoise) == 0 && fh.blendingInfo.Mode == BlendReplace {
		ecOK := true
		for e, ec := range hdr.extraChannels {
			if fh.ecBlendingInfo[e].Mode != BlendReplace || fh.ecUpsampling[e] > 1 || ec.DimShift > 0 {
				ecOK = false
				break
			}
		}
		if ecOK {
			chOK := true
			if vd == nil {
				if len(gmod.channels) < numColor+numExtra {
					chOK = false
				} else {
					for c := range numColor {
						if gmod.channels[c].w != codedW || gmod.channels[c].h != codedH {
							chOK = false
							break
						}
					}
				}
			}
			if chOK && numExtra > 0 {
				if len(gmod.channels) < extraModStart+numExtra {
					chOK = false
				} else {
					for e := range numExtra {
						ch := &gmod.channels[extraModStart+e]
						if ch.w != codedW || ch.h != codedH {
							chOK = false
							break
						}
					}
				}
			}
			if chOK {
				alignX, alignY := 8, 8
				if vd != nil && vd.anySub {
					maxHS := max(vd.chanHShift[0], max(vd.chanHShift[1], vd.chanHShift[2]))
					maxVS := max(vd.chanVShift[0], max(vd.chanVShift[1], vd.chanVShift[2]))
					alignX = 8 << maxHS
					alignY = 8 << maxVS
				}
				ox := max(0, roi.Min.X-16) &^ (alignX - 1)
				oy := max(0, roi.Min.Y-16) &^ (alignY - 1)
				ex := min(codedW, roi.Max.X+16)
				ey := min(codedH, roi.Max.Y+16)
				cand := image.Rect(ox, oy, ex, ey)
				if !cand.Empty() && int64(cand.Dx())*int64(cand.Dy())*4 < int64(codedW)*int64(codedH)*3 {
					localRect = cand
					useLocalROI = true
				}
			}
		}
	}
	workW, workH := codedW, codedH
	if useLocalROI {
		workW, workH = localRect.Dx(), localRect.Dy()
	}
	if directImg != nil && vd == nil && !hdr.xybEncoded && !fh.doYCbCr && !hdr.bitDepth.FloatSample && hdr.bitDepth.BitsPerSample == 8 &&
		fh.upsampling == 1 && !fh.restoration.Gaborish && fh.restoration.EPFIters == 0 &&
		fh.flags&(FlagPatches|FlagSplines|FlagNoise|FlagUseLFFrame) == 0 &&
		fh.frameType == FrameRegular && fh.lfLevel == 0 && fh.normalFrame &&
		!useLocalROI && (outROI == nil || outROI.Empty()) && !st.usedPreBlendICC &&
		numColor == 3 && hdr.colorEncoding.ColorSpace == ColorSpaceRGB &&
		(opts.Uncoalesced || fh.duration > 0 || fh.isLast) {
		layoutOK := opts.Uncoalesced
		if !layoutOK && fh.fullFrame && fh.resetsCanvas && fh.blendingInfo.Mode == BlendReplace && fh.x0 == 0 && fh.y0 == 0 && fh.width == hdr.width && fh.height == hdr.height {
			layoutOK = true
			for _, ebi := range fh.ecBlendingInfo {
				if ebi.Mode != BlendReplace {
					layoutOK = false
					break
				}
			}
		}
		if layoutOK && (numExtra == 0 || (numExtra == 1 && hdr.extraChannels[0].Type == ExtraChannelAlpha)) && len(gmod.channels) >= numColor+numExtra {
			var aInt []int32
			srcPremul := false
			extraOK := true
			if numExtra == 1 {
				ec := hdr.extraChannels[0]
				if fh.ecUpsampling[0] != 1 || ec.DimShift != 0 || ec.BitDepth.FloatSample || ec.BitDepth.BitsPerSample != 8 || (opts.UnpremultiplyAlpha && ec.AlphaAssociated) {
					extraOK = false
				} else {
					chA := &gmod.channels[numColor]
					if chA.w != codedW || chA.h != codedH || len(chA.data) < codedW*codedH {
						extraOK = false
					} else {
						aInt = chA.data
						srcPremul = ec.AlphaAssociated
					}
				}
			}
			if extraOK && isModular8BitSRGBNoOpColor(hdr, opts, srcPremul) {
				c0, c1, c2 := &gmod.channels[0], &gmod.channels[1], &gmod.channels[2]
				if c0.w == codedW && c0.h == codedH && len(c0.data) >= codedW*codedH &&
					c1.w == codedW && c1.h == codedH && len(c1.data) >= codedW*codedH &&
					c2.w == codedW && c2.h == codedH && len(c2.data) >= codedW*codedH {
					ori := OrientationIdentity
					if !opts.KeepOrientation && !opts.Uncoalesced && hdr.orientation > OrientationIdentity {
						ori = hdr.orientation
					}
					*directImg = packModular8BitSRGBImage(codedW, codedH, c0.data, c1.data, c2.data, aInt, srcPremul, ori)
					return nil, nil
				}
			}
		}
	}
	lazyFloat := preserveInt && (!fh.canReference || fh.isLast) && fh.lfLevel == 0 && fh.blendingInfo.Mode == BlendReplace &&
		(fh.fullFrame || opts.Uncoalesced) &&
		!(hdr.colorEncoding.ColorSpace == ColorSpaceGray && numColor == 3) &&
		opts.OutputColorEncoding == nil && len(opts.OutputICCProfile) == 0 && opts.DisplayNits == 0 &&
		len(gmod.channels) >= numColor+numExtra
	if lazyFloat {
		for e, ec := range hdr.extraChannels {
			if fh.ecUpsampling[e] != 1 || ec.DimShift != 0 || ec.BitDepth.FloatSample {
				lazyFloat = false
				break
			}
			if opts.RenderSpotColor && ec.Type == ExtraChannelSpotColor {
				lazyFloat = false
				break
			}
			if opts.UnpremultiplyAlpha && ec.Type == ExtraChannelAlpha && ec.AlphaAssociated {
				lazyFloat = false
				break
			}
		}
	}
	if lazyFloat {
		for i := range numColor + numExtra {
			ch := &gmod.channels[i]
			if ch.w != codedW || ch.h != codedH || len(ch.data) < codedW*codedH {
				lazyFloat = false
				break
			}
		}
	}
	if lazyFloat {
		isVisible := fh.normalFrame && (opts.Uncoalesced || fh.duration > 0 || fh.isLast)
		if !isVisible {
			return nil, nil
		}
		outW, outH := codedW, codedH
		if useLocalROI {
			sw, sh := roi.Dx(), roi.Dy()
			for i := range numColor + numExtra {
				src := gmod.channels[i].data
				dst := make([]int32, sw*sh)
				for y := range sh {
					sOff := (roi.Min.Y+y)*codedW + roi.Min.X
					copy(dst[y*sw:(y+1)*sw], src[sOff:sOff+sw])
				}
				rawIntPlanes[i] = dst
			}
			outW, outH = sw, sh
		} else {
			for i := range numColor + numExtra {
				rawIntPlanes[i] = gmod.channels[i].data
			}
		}
		if !opts.KeepOrientation && !opts.Uncoalesced && hdr.orientation > OrientationIdentity {
			srcW, srcH := outW, outH
			for i := range rawIntPlanes {
				rawIntPlanes[i], outW, outH = applyOrientationPlane(rawIntPlanes[i], srcW, srcH, hdr.orientation)
			}
		}
		res := &Raster{
			Width:              outW,
			Height:             outH,
			ColorChannels:      numColor,
			BitDepth:           hdr.bitDepth,
			ColorEncoding:      hdr.colorEncoding,
			ICCProfile:         append([]byte(nil), hdr.iccProfile...),
			ToneMapping:        hdr.toneMapping,
			OpsinInverseMatrix: hdr.opsinMatrix,
			ExtraChannels:      append([]ExtraChannelInfo(nil), hdr.extraChannels...),
			IntPlanes:          rawIntPlanes,
		}
		if !useLocalROI && outROI != nil && !outROI.Empty() {
			targetRect := *outROI
			if opts.Uncoalesced {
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
	allTempColor := false
	isFrameVisible := fh.normalFrame && (opts.Uncoalesced || fh.duration > 0 || fh.isLast)
	willRotate := !opts.KeepOrientation && !opts.Uncoalesced && hdr.orientation > OrientationIdentity
	willBlendNew := !opts.Uncoalesced && (!fh.fullFrame || fh.blendingInfo.Mode != BlendReplace)
	willColorConv := opts.OutputColorEncoding != nil || len(opts.OutputICCProfile) > 0 || opts.DisplayNits > 0 || (opts.CMS != nil && hdr.xybEncoded && hdr.colorEncoding.WantICC)
	willCrop := !useLocalROI && outROI != nil && !outROI.Empty()
	var vdPoolMask [3]bool
	if fh.lfLevel == 0 {
		allTempColor = directImg != nil || willRotate || fh.upsampling > 1 || useLocalROI || willCrop || willBlendNew || willColorConv || fh.frameType == FrameReferenceOnly || !isFrameVisible
		if allTempColor {
			vdPoolMask = [3]bool{true, true, true}
		} else {
			if fh.doYCbCr {
				var fhS, fvS [3]int
				maxH, maxV := 0, 0
				for c := range 3 {
					switch fh.jpegUpsampling[c] {
					case 1:
						fhS[c], fvS[c] = 1, 1
					case 2:
						fhS[c] = 1
					case 3:
						fvS[c] = 1
					}
					if fhS[c] > maxH {
						maxH = fhS[c]
					}
					if fvS[c] > maxV {
						maxV = fvS[c]
					}
				}
				for c := range 3 {
					if maxH-fhS[c] > 0 || maxV-fvS[c] > 0 {
						vdPoolMask[c] = true
					}
				}
			}
			if hdr.colorEncoding.ColorSpace == ColorSpaceGray {
				vdPoolMask[1] = true
				vdPoolMask[2] = true
			}
		}
	}
	allocFloatPlane := func(n int, pooled bool) []float32 {
		if pooled && n > 0 {
			b := getFilterBuf(n)
			poolBufs = append(poolBufs, b)
			return b.data
		}
		return make([]float32, n)
	}
	extraTemp := func(e int) bool {
		if fh.lfLevel != 0 {
			return false
		}
		if directImg != nil || willRotate || useLocalROI || willCrop || fh.frameType == FrameReferenceOnly || !isFrameVisible {
			return true
		}
		if !opts.Uncoalesced && (!fh.fullFrame || fh.ecBlendingInfo[e].Mode != BlendReplace) {
			return true
		}
		if fh.ecUpsampling[e] > 1 || hdr.extraChannels[e].DimShift > 0 {
			return true
		}
		return willColorConv && hdr.extraChannels[e].Type == ExtraChannelBlack
	}
	if vd != nil {
		var recROI *image.Rectangle
		if useLocalROI {
			recROI = &localRect
		}
		vp, vws, vhs, vbufs, rerr := reconstructVarDCTPlanesROIPooled(ctx, vd, fh, hdr, opts.Workers, recROI, vdPoolMask)
		if rerr != nil {
			return nil, rerr
		}
		vd.releaseCoeffs()
		for c := range 3 {
			planes[c] = vp[c]
			ws[c] = vws[c]
			hs[c] = vhs[c]
			if vbufs[c] != nil {
				poolBufs = append(poolBufs, vbufs[c])
			}
		}
	} else {
		if len(gmod.channels) < numColor+numExtra {
			return nil, formatErr("modular", "decoded channel count too small")
		}
		if hdr.xybEncoded {
			yCh := gmod.channels[0].data
			xCh := gmod.channels[1].data
			bCh := gmod.channels[2].data
			if len(yCh) < codedW*codedH || len(xCh) < codedW*codedH || len(bCh) < codedW*codedH {
				return nil, formatErr("modular", "decoded XYB channel dimensions mismatch")
			}
			n := workW * workH
			px := allocFloatPlane(n, vdPoolMask[0])
			py := allocFloatPlane(n, vdPoolMask[1])
			pb := allocFloatPlane(n, vdPoolMask[2])
			mx, my, mb := lfDequant[0], lfDequant[1], lfDequant[2]
			if useLocalROI {
				ox, oy := localRect.Min.X, localRect.Min.Y
				for y := range workH {
					sOff := (oy+y)*codedW + ox
					dOff := y * workW
					for x := range workW {
						yv := float32(yCh[sOff+x])
						px[dOff+x] = float32(xCh[sOff+x]) * mx
						py[dOff+x] = yv * my
						pb[dOff+x] = (float32(bCh[sOff+x]) + yv) * mb
					}
				}
			} else {
				for i := range n {
					yv := float32(yCh[i])
					px[i] = float32(xCh[i]) * mx
					py[i] = yv * my
					pb[i] = (float32(bCh[i]) + yv) * mb
				}
			}
			planes[0], planes[1], planes[2] = px, py, pb
			ws[0], ws[1], ws[2] = workW, workW, workW
			hs[0], hs[1], hs[2] = workH, workH, workH
		} else {
			for c := range numColor {
				ch := &gmod.channels[c]
				if len(ch.data) < ch.w*ch.h {
					return nil, formatErr("modular", "decoded color channel data truncated")
				}
				poolColor := allTempColor || (c < 3 && vdPoolMask[c])
				if useLocalROI && ch.w == codedW && ch.h == codedH {
					ox, oy := localRect.Min.X, localRect.Min.Y
					p := allocFloatPlane(workW*workH, poolColor)
					var ip []int32
					if preserveInt {
						ip = make([]int32, workW*workH)
					}
					for y := range workH {
						sOff := (oy+y)*codedW + ox
						dOff := y * workW
						srcRow := ch.data[sOff : sOff+workW]
						if fh.doYCbCr && !hdr.bitDepth.FloatSample {
							convertModularSignedIntRangeToFloat(p[dOff:dOff+workW], srcRow, hdr.bitDepth)
						} else {
							convertModularIntRangeToFloat(p[dOff:dOff+workW], srcRow, hdr.bitDepth)
						}
						if ip != nil {
							copy(ip[dOff:dOff+workW], srcRow)
						}
					}
					planes[c] = p
					ws[c] = workW
					hs[c] = workH
					if preserveInt {
						rawIntPlanes[c] = ip
					}
					continue
				}
				p := allocFloatPlane(ch.w*ch.h, poolColor)
				if fh.doYCbCr && !hdr.bitDepth.FloatSample {
					convertModularSignedIntRangeToFloat(p, ch.data, hdr.bitDepth)
				} else {
					convertModularIntPlaneToFloatInto(p, ch.data, hdr.bitDepth)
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
		poolExtra := extraTemp(e)
		if useLocalROI && ch.w == codedW && ch.h == codedH {
			ox, oy := localRect.Min.X, localRect.Min.Y
			p := allocFloatPlane(workW*workH, poolExtra)
			var ip []int32
			if preserveInt && !ec.BitDepth.FloatSample {
				ip = make([]int32, workW*workH)
			} else if preserveInt {
				preserveInt = false
				rawIntPlanes = nil
			}
			for y := range workH {
				sOff := (oy+y)*codedW + ox
				dOff := y * workW
				srcRow := ch.data[sOff : sOff+workW]
				convertModularIntRangeToFloat(p[dOff:dOff+workW], srcRow, ec.BitDepth)
				if ip != nil {
					copy(ip[dOff:dOff+workW], srcRow)
				}
			}
			planes[numColor+e] = p
			ws[numColor+e] = workW
			hs[numColor+e] = workH
			if ip != nil {
				rawIntPlanes[numColor+e] = ip
			}
			continue
		}
		p := allocFloatPlane(ch.w*ch.h, poolExtra)
		convertModularIntPlaneToFloatInto(p, ch.data, ec.BitDepth)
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
	if !preserveInt {
		gmod.releasePoolBufs()
		gmod.channels = nil
	}
	if fh.doYCbCr {
		upBufs := applyJPEGUpsamplingPooled(planes, ws, hs, fh.jpegUpsampling, workW, workH, allTempColor)
		for c := range 3 {
			if upBufs[c] != nil {
				poolBufs = append(poolBufs, upBufs[c])
			}
		}
	}
	if fh.restoration.Gaborish || fh.restoration.EPFIters > 0 {
		gabNonUniformGray := numColor == 1 && fh.restoration.Gaborish && fh.restoration.GabCustom && fh.restoration.EPFIters > 0 &&
			(fh.restoration.GabWeights[0] != fh.restoration.GabWeights[1] || fh.restoration.GabWeights[0] != fh.restoration.GabWeights[2])
		if gabNonUniformGray {
			b1 := getFilterBuf(len(planes[0]))
			b2 := getFilterBuf(len(planes[0]))
			copy(b1.data, planes[0])
			copy(b2.data, planes[0])
			tmp3 := [][]float32{planes[0], b1.data, b2.data}
			applyRestorationFilters(tmp3, workW, workH, fh.restoration, false, nil, 0, opts.Workers)
			putFilterBuf(b1)
			putFilterBuf(b2)
			planes[0] = tmp3[0]
		} else {
			if vd != nil && numColor == 3 {
				if useLocalROI {
					sbw := (workW + 7) / 8
					sbh := (workH + 7) / 8
					bx0 := localRect.Min.X / 8
					by0 := localRect.Min.Y / 8
					sigBuf := getFilterBuf(sbw * sbh)
					localSigma := sigBuf.data
					for by := range sbh {
						copy(localSigma[by*sbw:(by+1)*sbw], vd.sigmaMap[(by0+by)*vd.blocksW+bx0:(by0+by)*vd.blocksW+bx0+sbw])
					}
					applyRestorationFilters(planes[:3], workW, workH, fh.restoration, true, localSigma, sbw, opts.Workers)
					putFilterBuf(sigBuf)
				} else {
					applyRestorationFilters(planes[:3], workW, workH, fh.restoration, true, vd.sigmaMap, vd.blocksW, opts.Workers)
				}
			} else {
				applyRestorationFilters(planes[:numColor], workW, workH, fh.restoration, false, nil, 0, opts.Workers)
			}
		}
	}
	if vd != nil {
		vd.sigmaMap = nil
	}
	if fh.lfLevel > 0 {
		poolBufs = nil
		st.lfFrames[fh.lfLevel-1] = &refFrameBuffer{
			width:         codedW,
			height:        codedH,
			numColor:      numColor,
			savedBeforeCT: true,
			doYCbCr:       fh.doYCbCr,
			widths:        append([]int(nil), ws...),
			heights:       append([]int(nil), hs...),
			planes:        planes,
		}
		if err := checkSessionRefMemory(opts.Limits, st); err != nil {
			return nil, err
		}
		return nil, nil
	}
	frameW := int(fh.width)
	frameH := int(fh.height)
	if fh.upsampling == 1 {
		for e := range numExtra {
			chIdx := numColor + e
			if fh.ecUpsampling[e] > 1 || hdr.extraChannels[e].DimShift > 0 {
				planes[chIdx] = upsampleExtraChannelWithHeader(planes[chIdx], ws[chIdx], hs[chIdx], int(fh.ecUpsampling[e]), int(hdr.extraChannels[e].DimShift), frameW, frameH, hdr)
				ws[chIdx], hs[chIdx] = frameW, frameH
			}
		}
		if len(patches) > 0 {
			padW, padH := frameW, frameH
			if vd != nil {
				padW = ((frameW + 7) / 8) * 8
				padH = ((frameH + 7) / 8) * 8
			}
			if err := renderPatchesPadded(planes, numColor, frameW, frameH, padW, padH, patches, st.refs, hdr); err != nil {
				return nil, err
			}
		}
		if splines != nil && (numColor == 1 || numColor == 3) {
			if err := renderSplines(planes[:numColor], frameW, frameH, splines); err != nil {
				return nil, err
			}
		}
	} else {
		if len(patches) > 0 {
			if err := validateUpsampledPatches(patches, fh, hdr, numExtra); err != nil {
				return nil, err
			}
			padW, padH := codedW, codedH
			if vd != nil {
				padW = ((codedW + 7) / 8) * 8
				padH = ((codedH + 7) / 8) * 8
			}
			if err := renderPatchesPadded(planes, numColor, codedW, codedH, padW, padH, patches, st.refs, hdr); err != nil {
				return nil, err
			}
		}
		if splines != nil && (numColor == 1 || numColor == 3) {
			if err := renderSplines(planes[:numColor], codedW, codedH, splines); err != nil {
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
		renderNoise(planes[:numColor], frameW, frameH, fh.groupDim(), noise, st.visFrameIdx, st.invisFrameIdx, baseCorrX, baseCorrB)
	}
	if fh.saveBeforeCT && (fh.frameType == FrameReferenceOnly || fh.canReference) {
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
	if directImg != nil && hdr.xybEncoded && fh.normalFrame && fh.frameType == FrameRegular && fh.isLast && !fh.canReference && !useLocalROI && (outROI == nil || outROI.Empty()) &&
		opts.OutputColorEncoding == nil && len(opts.OutputICCProfile) == 0 && opts.DisplayNits == 0 && opts.CMS == nil && !opts.RenderSpotColor && !st.usedPreBlendICC {
		ecBlendOK := opts.Uncoalesced
		if !ecBlendOK && fh.fullFrame && fh.blendingInfo.Mode == BlendReplace && frameW == int(hdr.width) && frameH == int(hdr.height) {
			ecBlendOK = true
			for _, ebi := range fh.ecBlendingInfo {
				if ebi.Mode != BlendReplace {
					ecBlendOK = false
					break
				}
			}
		}
		hasBlack := false
		alphaIdx := -1
		for e, ec := range hdr.extraChannels {
			if ec.Type == ExtraChannelBlack {
				hasBlack = true
				break
			}
			if ec.Type == ExtraChannelAlpha && alphaIdx < 0 {
				alphaIdx = e
			}
		}
		srcPremul := alphaIdx >= 0 && hdr.extraChannels[alphaIdx].AlphaAssociated
		isStdXYBSRGB := isStdSRGBEncoding(hdr.colorEncoding, TransferSRGB)
		isAutoSRGB := hdr.colorEncoding.WantICC && !srcPremul
		if ecBlendOK && !hasBlack && (isStdXYBSRGB || isAutoSRGB) {
			outW, outH := frameW, frameH
			rP, gP, bP := planes[0], planes[1], planes[2]
			var aP []float32
			if alphaIdx >= 0 && numColor+alphaIdx < len(planes) && len(planes[numColor+alphaIdx]) >= frameW*frameH {
				aP = planes[numColor+alphaIdx]
			} else {
				srcPremul = false
			}
			if !opts.KeepOrientation && !opts.Uncoalesced && hdr.orientation > OrientationIdentity {
				var rb, gb, bb, ab *float32Buf
				rP, outW, outH, rb = applyOrientationPlanePooled(rP, frameW, frameH, hdr.orientation)
				gP, _, _, gb = applyOrientationPlanePooled(gP, frameW, frameH, hdr.orientation)
				bP, _, _, bb = applyOrientationPlanePooled(bP, frameW, frameH, hdr.orientation)
				if rb != nil {
					poolBufs = append(poolBufs, rb)
				}
				if gb != nil {
					poolBufs = append(poolBufs, gb)
				}
				if bb != nil {
					poolBufs = append(poolBufs, bb)
				}
				if aP != nil {
					aP, _, _, ab = applyOrientationPlanePooled(aP, frameW, frameH, hdr.orientation)
					if ab != nil {
						poolBufs = append(poolBufs, ab)
					}
				}
			}
			highDepth := hdr.bitDepth.FloatSample || hdr.bitDepth.BitsPerSample > 8
			if alphaIdx >= 0 && (hdr.extraChannels[alphaIdx].BitDepth.FloatSample || hdr.extraChannels[alphaIdx].BitDepth.BitsPerSample > 8) {
				highDepth = true
			}
			*directImg = packFusedSRGBImage(fusedSRGBConfig{
				w:               outW,
				h:               outH,
				rPlane:          rP,
				gPlane:          gP,
				bPlane:          bP,
				aPlane:          aP,
				srcMode:         fusedSrcXYBRaw,
				dstGray:         hdr.colorChannels() == 1,
				highDepth:       highDepth,
				unpremulAfter:   srcPremul && opts.UnpremultiplyAlpha,
				outPremul:       srcPremul && !opts.UnpremultiplyAlpha,
				inPlace:         true,
				oim:             hdr.opsinMatrix,
				intensityTarget: hdr.toneMapping.IntensityTarget,
			})
			return nil, nil
		}
	}
	convertedXYBToICC := false
	spotRenderedEarly := false
	if hdr.xybEncoded {
		willEarlySpot := false
		if opts.RenderSpotColor && !hdr.colorEncoding.WantICC && fh.normalFrame && (opts.Uncoalesced || (fh.resetsCanvas && (fh.duration > 0 || fh.isLast) && !fh.canReference)) {
			for _, ec := range hdr.extraChannels {
				if ec.Type == ExtraChannelSpotColor {
					willEarlySpot = true
					break
				}
			}
		}
		if !willEarlySpot && isStdSRGBEncoding(hdr.colorEncoding, TransferSRGB) {
			xybToSRGBPlanesFused(planes[0], planes[1], planes[2], hdr.colorEncoding.ColorSpace == ColorSpaceGray, hdr.opsinMatrix, hdr.toneMapping.IntensityTarget)
			if hdr.colorEncoding.ColorSpace == ColorSpaceGray {
				nextPlanes := make([][]float32, 1+numExtra)
				nextPlanes[0] = planes[0]
				copy(nextPlanes[1:], planes[3:])
				planes = nextPlanes
				numColor = 1
			}
		} else {
			applyXYBToLinearTarget(planes, hdr)
			if hdr.colorEncoding.ColorSpace == ColorSpaceGray {
				nextPlanes := make([][]float32, 1+numExtra)
				nextPlanes[0] = planes[0]
				copy(nextPlanes[1:], planes[3:])
				planes = nextPlanes
				numColor = 1
			}
			if willEarlySpot {
				renderSpotColors(planes, hdr, true)
				spotRenderedEarly = true
				rawIntPlanes = nil
			}
			applyTargetTransferOETF(planes, hdr)
		}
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
			if cmsOK {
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
	if fh.frameType == FrameReferenceOnly {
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
	if useLocalROI {
		canvas = planes
		outW, outH = workW, workH
	} else if opts.Uncoalesced {
		canvas = planes
		outW, outH = frameW, frameH
		if fh.canReference && !fh.saveBeforeCT {
			cp := make([][]float32, len(planes))
			for i, p := range planes {
				cp[i] = append([]float32(nil), p...)
			}
			st.refs[fh.saveAsReference] = &refFrameBuffer{width: frameW, height: frameH, numColor: numColor, savedBeforeCT: false, planes: cp}
			if err := checkSessionRefMemory(opts.Limits, st); err != nil {
				return nil, err
			}
		}
	} else {
		if st.fromIndexSeek {
			if (!fh.fullFrame || fh.blendingInfo.Mode != BlendReplace) && st.refs[fh.blendingInfo.Source] == nil {
				return nil, formatErr("decoder", "indexed seek missing referenced frame slot")
			}
			for _, ebi := range fh.ecBlendingInfo {
				if (!fh.fullFrame || ebi.Mode != BlendReplace) && st.refs[ebi.Source] == nil {
					return nil, formatErr("decoder", "indexed seek missing referenced extra channel slot")
				}
			}
		}
		canvas, err = blendFrameToCanvas(planes, fh, hdr, st.refs)
		if err != nil {
			return nil, err
		}
		outW, outH = int(hdr.width), int(hdr.height)
		if fh.canReference && !fh.saveBeforeCT {
			cp := make([][]float32, len(canvas))
			for i, p := range canvas {
				cp[i] = append([]float32(nil), p...)
			}
			st.refs[fh.saveAsReference] = &refFrameBuffer{width: int(hdr.width), height: int(hdr.height), numColor: numColor, savedBeforeCT: false, planes: cp}
			if err := checkSessionRefMemory(opts.Limits, st); err != nil {
				return nil, err
			}
		}
	}
	isVisible := fh.normalFrame && (opts.Uncoalesced || fh.duration > 0 || fh.isLast)
	if !isVisible {
		return nil, nil
	}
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
	if useLocalROI {
		sub := roi.Sub(localRect.Min)
		sw, sh := sub.Dx(), sub.Dy()
		for i, p := range canvas {
			dst := make([]float32, sw*sh)
			for y := range sh {
				sOff := (sub.Min.Y+y)*outW + sub.Min.X
				copy(dst[y*sw:(y+1)*sw], p[sOff:sOff+sw])
			}
			canvas[i] = dst
		}
		if rawIntPlanes != nil {
			for i, p := range rawIntPlanes {
				dst := make([]int32, sw*sh)
				for y := range sh {
					sOff := (sub.Min.Y+y)*outW + sub.Min.X
					copy(dst[y*sw:(y+1)*sw], p[sOff:sOff+sw])
				}
				rawIntPlanes[i] = dst
			}
		}
		outW, outH = sw, sh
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
	if !useLocalROI && outROI != nil && !outROI.Empty() {
		targetRect := *outROI
		if opts.Uncoalesced {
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

// rasterToImage 将已解码Raster转换为标准库image.Image，并在默认XYB+ICC线性输出模式下通过单趟L1融合应用sRGB OETF
// 入参: r 已解码的高精度光栅图像, hdr 码流头配置, opts 解码选项, inPlace 为真时允许就地修改r的色彩平面以避免大拷贝
// 返回: image.Image 标准库图像对象
func rasterToImage(r *Raster, hdr *codestreamHeader, opts DecodeOptions, inPlace bool) image.Image {
	if r == nil {
		return nil
	}
	autoSRGB := hdr != nil && hdr.xybEncoded && hdr.colorEncoding.WantICC &&
		opts.OutputColorEncoding == nil && len(opts.OutputICCProfile) == 0 && opts.CMS == nil
	if autoSRGB && r.ColorEncoding.TransferFunction == TransferLinear && len(r.Planes) >= r.ColorChannels {
		if r.Width > 0 && r.Height > 0 && r.BlackIndex() < 0 && (r.ColorChannels == 1 || r.ColorChannels == 3) {
			hi, nPixU := bits.Mul(uint(r.Width), uint(r.Height))
			if hi == 0 && nPixU <= uint(int(^uint(0)>>1)) {
				nPix := int(nPixU)
				planesOK := true
				for c := range r.ColorChannels {
					if len(r.Planes[c]) < nPix {
						planesOK = false
						break
					}
				}
				if planesOK {
					alphaIdx := r.AlphaIndex()
					var aPlane []float32
					srcPremul := false
					if alphaIdx >= 0 && r.ColorChannels+alphaIdx < len(r.Planes) && len(r.Planes[r.ColorChannels+alphaIdx]) >= nPix {
						aPlane = r.Planes[r.ColorChannels+alphaIdx]
						srcPremul = r.ExtraChannels[alphaIdx].AlphaAssociated
					}
					highDepth := r.BitDepth.FloatSample || r.BitDepth.BitsPerSample > 8
					if alphaIdx >= 0 && (r.ExtraChannels[alphaIdx].BitDepth.FloatSample || r.ExtraChannels[alphaIdx].BitDepth.BitsPerSample > 8) {
						highDepth = true
					}
					cfg := fusedSRGBConfig{
						w:               r.Width,
						h:               r.Height,
						rPlane:          r.Planes[0],
						aPlane:          aPlane,
						srcMode:         fusedSrcLinearSRGB,
						srcGray:         r.ColorChannels == 1,
						dstGray:         r.ColorChannels == 1,
						highDepth:       highDepth,
						unpremulBefore:  srcPremul,
						repremulAfter:   srcPremul,
						outPremul:       srcPremul,
						inPlace:         inPlace,
						intensityTarget: r.ToneMapping.IntensityTarget,
					}
					if r.ColorChannels >= 3 {
						cfg.gPlane = r.Planes[1]
						cfg.bPlane = r.Planes[2]
					}
					return packFusedSRGBImage(cfg)
				}
			}
		}
		cp := *r
		if !inPlace {
			cp.Planes = make([][]float32, len(r.Planes))
			for c := range r.ColorChannels {
				cp.Planes[c] = append([]float32(nil), r.Planes[c]...)
			}
			copy(cp.Planes[r.ColorChannels:], r.Planes[r.ColorChannels:])
		}
		assocIdx := findAssocAlphaIdx(cp.ExtraChannels, cp.ColorChannels, cp.Planes)
		if assocIdx >= 0 {
			scaleAssocAlphaPlanes(cp.Planes, cp.ColorChannels, cp.ExtraChannels, assocIdx, false, false)
		}
		if cp.ColorChannels == 1 {
			applyTransferOETF(cp.Planes[0], nil, nil, defaultColorEncoding(true), cp.ToneMapping.IntensityTarget)
		} else if len(cp.Planes) >= 3 {
			applyTransferOETF(cp.Planes[0], cp.Planes[1], cp.Planes[2], defaultColorEncoding(false), cp.ToneMapping.IntensityTarget)
		}
		if assocIdx >= 0 {
			scaleAssocAlphaPlanes(cp.Planes, cp.ColorChannels, cp.ExtraChannels, assocIdx, true, false)
		}
		cp.ColorEncoding.TransferFunction = TransferSRGB
		cp.IntPlanes = nil
		return cp.Image()
	}
	return r.Image()
}

// findAssocAlphaIdx 查找首个存在于planes中的关联预乘Alpha扩展通道索引，不存在时返回-1
// 入参: extras 扩展通道信息切片, colorCh 主色彩通道数, planes 完整通道平面切片
// 返回: int 关联Alpha扩展通道索引，不存在时返回-1
func findAssocAlphaIdx(extras []ExtraChannelInfo, colorCh int, planes [][]float32) int {
	for e := range extras {
		if extras[e].Type == ExtraChannelAlpha && extras[e].AlphaAssociated && colorCh+e < len(planes) {
			return e
		}
	}
	return -1
}

// scaleAssocAlphaPlanes 按关联预乘Alpha平面就地执行解预乘或重预乘缩放
// 入参: planes 完整通道平面切片, colorCh 主色彩通道数, extras 扩展通道信息切片, alphaIdx 关联Alpha扩展通道索引, premul 为真时乘Alpha否则除Alpha, includeBlack 是否同步处理ExtraChannelBlack通道
func scaleAssocAlphaPlanes(planes [][]float32, colorCh int, extras []ExtraChannelInfo, alphaIdx int, premul, includeBlack bool) {
	aPlane := planes[colorCh+alphaIdx]
	apply := func(cp []float32) {
		n := min(len(cp), len(aPlane))
		if premul {
			for i := range n {
				cp[i] *= aPlane[i]
			}
			return
		}
		for i := range n {
			if a := aPlane[i]; a > 1e-6 {
				cp[i] /= a
			} else {
				cp[i] = 0
			}
		}
	}
	for c := range colorCh {
		apply(planes[c])
	}
	if includeBlack {
		for k := range extras {
			if extras[k].Type == ExtraChannelBlack && colorCh+k < len(planes) {
				apply(planes[colorCh+k])
			}
		}
	}
}

// finalizeColorAndPremul 执行输出色彩空间转换与预乘Alpha解预乘和重预乘保护，保证非线性或CMYK转换在直通Alpha空间下完成
// 入参: ctx 用于取消控制的Context, canvas 当前画布平面, rawIntPlanes 可选无损整数平面, hdr 码流头, opts 解码选项, isLinear 当前色彩平面是否处于Linear sRGB中间态
// 返回: [][]float32 处理后的通道平面, ColorEncoding 输出色彩编码, []byte 输出ICC配置, int 输出主色通道数, []ExtraChannelInfo 输出扩展通道列表, [][]int32 处理后的无损整数平面, error 取消或外部CMS转换错误
func finalizeColorAndPremul(
	ctx context.Context,
	canvas [][]float32,
	rawIntPlanes [][]int32,
	hdr *codestreamHeader,
	opts DecodeOptions,
	isLinear bool,
) ([][]float32, ColorEncoding, []byte, int, []ExtraChannelInfo, [][]int32, error) {
	outCE := hdr.colorEncoding
	outICC := append([]byte(nil), hdr.iccProfile...)
	outColorCh := hdr.colorChannels()
	outExtra := append([]ExtraChannelInfo(nil), hdr.extraChannels...)
	needColorConv := opts.OutputColorEncoding != nil || len(opts.OutputICCProfile) > 0 || opts.DisplayNits > 0 || (opts.CMS != nil && isLinear)
	if needColorConv {
		assocIdx := findAssocAlphaIdx(outExtra, outColorCh, canvas)
		if assocIdx >= 0 {
			scaleAssocAlphaPlanes(canvas, outColorCh, outExtra, assocIdx, false, true)
		}
		var cmsUsed bool
		var err error
		canvas, outCE, outICC, outColorCh, cmsUsed, err = convertOutputColorSpaceWithLimits(ctx, canvas, isLinear, hdr, opts.OutputColorEncoding, opts.OutputICCProfile, opts.DisplayNits, opts.CMS, outColorCh, opts.Limits)
		if err != nil {
			return nil, ColorEncoding{}, nil, 0, nil, nil, err
		}
		rawIntPlanes = nil
		canvas, outExtra = syncCMYKOutputPlanes(canvas, outExtra, outICC, outColorCh, hdr.bitDepth, cmsUsed)
		if assocIdx >= 0 {
			newAlphaIdx := findAssocAlphaIdx(outExtra, outColorCh, canvas)
			if newAlphaIdx >= 0 {
				if opts.UnpremultiplyAlpha {
					outExtra[newAlphaIdx].AlphaAssociated = false
				} else {
					scaleAssocAlphaPlanes(canvas, outColorCh, outExtra, newAlphaIdx, true, true)
				}
			}
		}
		return canvas, outCE, outICC, outColorCh, outExtra, rawIntPlanes, nil
	}
	if isLinear {
		outCE = defaultColorEncoding(outColorCh == 1)
		outCE.TransferFunction = TransferLinear
		outCE.RenderingIntent = hdr.colorEncoding.RenderingIntent
		outICC = nil
	}
	if opts.UnpremultiplyAlpha {
		if assocIdx := findAssocAlphaIdx(outExtra, outColorCh, canvas); assocIdx >= 0 {
			scaleAssocAlphaPlanes(canvas, outColorCh, outExtra, assocIdx, false, true)
			outExtra[assocIdx].AlphaAssociated = false
			rawIntPlanes = nil
		}
	}
	return canvas, outCE, outICC, outColorCh, outExtra, rawIntPlanes, nil
}

// resampleGainMapToROI 将完整画布坐标系下的增益图光栅双线性重采样对齐到主图裁剪区域roi
// 入参: gm 完整增益图光栅, fullW 主图显示总宽度, fullH 主图显示总高度, roi 主图裁剪矩形
// 返回: *Raster 尺寸与roi完全一致的裁剪增益图光栅
func resampleGainMapToROI(gm *Raster, fullW, fullH int, roi image.Rectangle) *Raster {
	gw, gh := gm.Width, gm.Height
	rw, rh := roi.Dx(), roi.Dy()
	srcPlanes := gm.floatPlanes(gw * gh)
	dstPlanes := make([][]float32, len(srcPlanes))
	directCopy := gw == fullW && gh == fullH && roi.Min.X >= 0 && roi.Min.Y >= 0 && roi.Max.X <= gw && roi.Max.Y <= gh
	scaleX := float64(gw) / float64(fullW)
	scaleY := float64(gh) / float64(fullH)
	for c, sp := range srcPlanes {
		dp := make([]float32, rw*rh)
		if directCopy {
			for y := range rh {
				srcOff := (roi.Min.Y+y)*gw + roi.Min.X
				copy(dp[y*rw:(y+1)*rw], sp[srcOff:srcOff+rw])
			}
			dstPlanes[c] = dp
			continue
		}
		for y := range rh {
			fy := (float64(roi.Min.Y+y)+0.5)*scaleY - 0.5
			y0 := int(math.Floor(fy))
			ty := fy - float64(y0)
			wy0 := 1 - ty
			y1 := min(gh-1, max(0, y0+1))
			y0 = min(gh-1, max(0, y0))
			y0Off := y0 * gw
			y1Off := y1 * gw
			row := y * rw
			for x := range rw {
				fx := (float64(roi.Min.X+x)+0.5)*scaleX - 0.5
				x0 := int(math.Floor(fx))
				tx := fx - float64(x0)
				wx0 := 1 - tx
				x1 := min(gw-1, max(0, x0+1))
				x0 = min(gw-1, max(0, x0))
				v00 := float64(sp[y0Off+x0])
				v10 := float64(sp[y0Off+x1])
				v01 := float64(sp[y1Off+x0])
				v11 := float64(sp[y1Off+x1])
				dp[row+x] = float32((v00*wx0+v10*tx)*wy0 + (v01*wx0+v11*tx)*ty)
			}
		}
		dstPlanes[c] = dp
	}
	cp := *gm
	cp.Width = rw
	cp.Height = rh
	cp.Planes = dstPlanes
	cp.IntPlanes = nil
	return &cp
}

// resolveCodestreamLevelFull 解析码流头并轻量扫描预览帧及各帧头以推导满足全流约束的jxll档次（5或10）
// 入参: codestream 完整JXL裸码流字节, requested 调用方显式请求的档次（0自动、5或10）
// 返回: uint8 推导出的档次（5或10）, error 码流头非法或超出显式档次上限时返回错误
func resolveCodestreamLevelFull(codestream []byte, requested uint8) (uint8, error) {
	br := newBitReader(codestream)
	hdr, err := readCodestreamHeader(br, Limits{})
	if err != nil {
		return 0, err
	}
	if err := br.zeroPadToByte(); err != nil {
		return 0, err
	}
	level, err := resolveCodestreamLevel(hdr, requested)
	if err != nil {
		return 0, err
	}
	exceedsL5 := level == 10
	isTrunc := func(err error) bool {
		if br.overrun > 0 {
			return true
		}
		var fe *FormatError
		return errors.As(err, &fe) && (fe.Detail == "unexpected end of bitstream" || fe.Detail == "frame TOC total length exceeds remaining data")
	}
	scanFrames := func() error {
		if hdr.havePreview && br.remainingBits() > 0 {
			pfh, perr := readFrameHeader(br, hdr, true)
			if perr != nil {
				if isTrunc(perr) {
					return nil
				}
				return perr
			}
			prevHdr := *hdr
			prevHdr.width = hdr.preview.Width
			prevHdr.height = hdr.preview.Height
			var prevInvis uint64
			if validateStrictFrameLevel(&prevHdr, pfh, 10, &prevInvis) != nil {
				return formatErr("encoder", "preview frame exceeds Level 10 limits")
			}
			if !exceedsL5 && validateStrictFrameLevel(&prevHdr, pfh, 5, &prevInvis) != nil {
				exceedsL5 = true
			}
			_, _, nSec, cerr := checkFrameLimits(Limits{}, &prevHdr, pfh)
			if cerr != nil {
				return cerr
			}
			ptoc, terr := readFrameTOCEx(br, nSec, false)
			if terr != nil {
				if isTrunc(terr) {
					return nil
				}
				return terr
			}
			maxInt := uint64(int(^uint(0) >> 1))
			if ptoc.totalLen > maxInt || ptoc.totalLen > uint64(br.remainingBits()/8) {
				return nil
			}
			if _, serr := br.readBytesAligned(int(ptoc.totalLen)); serr != nil {
				return nil
			}
		}
		var invisPix uint64
		for br.remainingBits() > 0 {
			fh, ferr := readFrameHeader(br, hdr, false)
			if ferr != nil {
				if isTrunc(ferr) {
					return nil
				}
				return ferr
			}
			var l10Invis uint64
			if err := validateStrictFrameLevel(hdr, fh, 10, &l10Invis); err != nil {
				return err
			}
			if !exceedsL5 {
				l5Invis := invisPix
				if validateStrictFrameLevel(hdr, fh, 5, &l5Invis) != nil {
					exceedsL5 = true
				} else {
					invisPix = l5Invis
				}
			}
			_, _, nSec, cerr := checkFrameLimits(Limits{}, hdr, fh)
			if cerr != nil {
				return cerr
			}
			toc, terr := readFrameTOCEx(br, nSec, false)
			if terr != nil {
				if isTrunc(terr) {
					return nil
				}
				return terr
			}
			maxInt := uint64(int(^uint(0) >> 1))
			if toc.totalLen > maxInt || toc.totalLen > uint64(br.remainingBits()/8) {
				return nil
			}
			if _, serr := br.readBytesAligned(int(toc.totalLen)); serr != nil {
				return nil
			}
			if fh.isLast {
				break
			}
		}
		return nil
	}
	if err := scanFrames(); err != nil {
		return 0, err
	}
	if requested == 5 && exceedsL5 {
		return 0, formatErr("encoder", "codestream frames exceed Level 5 limits")
	}
	if requested == 0 && exceedsL5 {
		return 10, nil
	}
	return level, nil
}

// syncCMYKOutputPlanes 在CMS色彩转换后按目标ICC是否为CMYK同步对齐ExtraChannelBlack扩展通道与平面布局
// 入参: canvas CMS转换后的通道平面, outExtra 扩展通道描述列表, outICC 目标ICC配置字节, outColorCh 输出主色通道数, bd 主通道位深, cmsUsed 是否执行了CMS转换
// 返回: [][]float32 对齐后的通道平面切片, []ExtraChannelInfo 同步更新后的扩展通道列表
func syncCMYKOutputPlanes(canvas [][]float32, outExtra []ExtraChannelInfo, outICC []byte, outColorCh int, bd BitDepth, cmsUsed bool) ([][]float32, []ExtraChannelInfo) {
	if !cmsUsed {
		return canvas, outExtra
	}
	dstIsCMYK := iccOutputColorSpace(outICC) == "CMYK"
	if dstIsCMYK && len(canvas) == 4+len(outExtra) {
		bi := -1
		for e, ec := range outExtra {
			if ec.Type == ExtraChannelBlack {
				bi = e
				break
			}
		}
		if bi >= 0 {
			repacked := make([][]float32, 3+len(outExtra))
			copy(repacked[:3], canvas[:3])
			copy(repacked[3:], canvas[4:])
			repacked[3+bi] = canvas[3]
			return repacked, outExtra
		}
		return canvas, append([]ExtraChannelInfo{{Type: ExtraChannelBlack, BitDepth: bd}}, outExtra...)
	}
	if !dstIsCMYK {
		blackCount := 0
		for _, ec := range outExtra {
			if ec.Type == ExtraChannelBlack {
				blackCount++
			}
		}
		if blackCount > 0 {
			filteredExtra := make([]ExtraChannelInfo, 0, len(outExtra)-blackCount)
			if len(canvas) == outColorCh+len(outExtra) {
				filteredPlanes := make([][]float32, 0, len(canvas)-blackCount)
				filteredPlanes = append(filteredPlanes, canvas[:outColorCh]...)
				for e, ec := range outExtra {
					if ec.Type == ExtraChannelBlack {
						continue
					}
					filteredExtra = append(filteredExtra, ec)
					filteredPlanes = append(filteredPlanes, canvas[outColorCh+e])
				}
				return filteredPlanes, filteredExtra
			}
			if len(canvas) == outColorCh+len(outExtra)-blackCount {
				for _, ec := range outExtra {
					if ec.Type != ExtraChannelBlack {
						filteredExtra = append(filteredExtra, ec)
					}
				}
				return canvas, filteredExtra
			}
		}
	}
	return canvas, outExtra
}

// checkSessionRefMemory 统计解码会话中全部活跃参考帧与LF帧槽位占用内存并校验MaxMemoryBytes上限
// 入参: limits 解码资源限制, st 多帧解码会话状态
// 返回: error 超出内存上限时返回LimitError
func checkSessionRefMemory(limits Limits, st *decodeSessionState) error {
	var total uint64
	addBuf := func(rb *refFrameBuffer) {
		if rb == nil {
			return
		}
		for _, p := range rb.planes {
			next, carry := bits.Add64(total, uint64(len(p))*4, 0)
			if carry != 0 {
				total = math.MaxUint64
				return
			}
			total = next
		}
	}
	for _, rb := range st.refs {
		addBuf(rb)
	}
	for _, rb := range st.lfFrames {
		addBuf(rb)
	}
	return checkLimitsMemory(limits, total, "reference frame buffers")
}

// cloneInfo 深拷贝Info结构体中的切片与指针字段以防止外部修改污染解码器状态
// 入参: info 待复制的图像与容器元信息
// 返回: Info 深拷贝后的独立副本
func cloneInfo(info Info) Info {
	cp := info
	if info.UpsamplingWeights != nil {
		uw := *info.UpsamplingWeights
		cp.UpsamplingWeights = &uw
	}
	if info.ICCProfile != nil {
		cp.ICCProfile = append([]byte(nil), info.ICCProfile...)
	}
	if info.ExtraChannels != nil {
		cp.ExtraChannels = append([]ExtraChannelInfo(nil), info.ExtraChannels...)
	}
	if info.Exif != nil {
		cp.Exif = append([]byte(nil), info.Exif...)
	}
	if info.Exifs != nil {
		cp.Exifs = make([][]byte, len(info.Exifs))
		for i, b := range info.Exifs {
			cp.Exifs[i] = append([]byte(nil), b...)
		}
	}
	if info.ExifTIFFOffsets != nil {
		cp.ExifTIFFOffsets = append([]uint32(nil), info.ExifTIFFOffsets...)
	}
	if info.XML != nil {
		cp.XML = make([][]byte, len(info.XML))
		for i, b := range info.XML {
			cp.XML[i] = append([]byte(nil), b...)
		}
	}
	if info.JUMBF != nil {
		cp.JUMBF = make([][]byte, len(info.JUMBF))
		for i, b := range info.JUMBF {
			cp.JUMBF[i] = append([]byte(nil), b...)
		}
	}
	if info.FrameIndex != nil {
		fi := *info.FrameIndex
		if info.FrameIndex.Entries != nil {
			fi.Entries = append([]FrameIndexEntry(nil), info.FrameIndex.Entries...)
		}
		cp.FrameIndex = &fi
	}
	if info.GainMap != nil {
		gm := *info.GainMap
		if info.GainMap.Metadata != nil {
			gm.Metadata = append([]byte(nil), info.GainMap.Metadata...)
		}
		if info.GainMap.AltICC != nil {
			gm.AltICC = append([]byte(nil), info.GainMap.AltICC...)
		}
		if info.GainMap.Codestream != nil {
			gm.Codestream = append([]byte(nil), info.GainMap.Codestream...)
		}
		cp.GainMap = &gm
	}
	if info.Boxes != nil {
		cp.Boxes = make([]Box, len(info.Boxes))
		for i, b := range info.Boxes {
			cp.Boxes[i] = Box{
				Type:       b.Type,
				Compressed: b.Compressed,
				Data:       append([]byte(nil), b.Data...),
			}
		}
	}
	return cp
}

// applyLFFrameToChannels 将已缓存的上一级LF参考帧填充到VarDCT低频平面或Modular主色与扩展通道中
// 入参: vd VarDCT帧数据（Modular帧时为nil）, gmod 全局Modular图像（可为nil）, fh 当前帧头, hdr 码流头配置, st 解码会话状态
// 返回: error LF级别非法或参考帧缺失损坏时返回错误
func applyLFFrameToChannels(
	vd *vardctFrameData,
	gmod *modularImage,
	fh *frameHeader,
	hdr *codestreamHeader,
	st *decodeSessionState,
) error {
	if fh.lfLevel >= 4 {
		return formatErr("frame", "invalid LF frame level")
	}
	lfBuf := st.lfFrames[fh.lfLevel]
	if lfBuf == nil || lfBuf.width <= 0 || lfBuf.height <= 0 {
		return formatErr("frame", "missing referenced LF frame")
	}
	lfColor := lfBuf.numColor
	if lfColor <= 0 {
		lfColor = len(lfBuf.planes)
	}
	if (lfColor != 1 && lfColor < 3) || len(lfBuf.planes) < lfColor {
		return formatErr("vardct", "corrupted referenced LF frame")
	}
	if vd != nil {
		for c := range 3 {
			srcIdx := c
			if lfColor == 1 {
				srcIdx = 0
			}
			if len(lfBuf.planes[srcIdx]) < lfBuf.width*lfBuf.height {
				return formatErr("vardct", "corrupted referenced LF frame")
			}
			cw, ch := vd.lfBlocksW[c], vd.lfBlocksH[c]
			for y := range ch {
				sy := min(y, lfBuf.height-1)
				for x := range cw {
					sx := min(x, lfBuf.width-1)
					vd.lfPlanes[c][y*cw+x] = float64(lfBuf.planes[srcIdx][sy*lfBuf.width+sx])
				}
			}
		}
		if gmod != nil && hdr != nil && len(hdr.extraChannels) > 0 {
			for e, ec := range hdr.extraChannels {
				lfIdx := lfColor + e
				if lfIdx >= len(lfBuf.planes) || e >= len(gmod.channels) {
					continue
				}
				ch := &gmod.channels[e]
				if ch.decoded || ch.w <= 0 || ch.h <= 0 || ch.w != lfBuf.width || ch.h != lfBuf.height {
					continue
				}
				srcP := lfBuf.planes[lfIdx]
				if len(srcP) < ch.w*ch.h {
					continue
				}
				ch.data = make([]int32, ch.w*ch.h)
				for i := range ch.data {
					ch.data[i] = floatToModularInt(srcP[i], ec.BitDepth)
				}
				ch.decoded = true
			}
		}
		return nil
	}
	if gmod != nil && hdr != nil {
		for c := range len(gmod.channels) {
			ch := &gmod.channels[c]
			if ch.decoded || ch.w <= 0 || ch.h <= 0 || ch.w != lfBuf.width || ch.h != lfBuf.height {
				continue
			}
			srcIdx := c
			bd := hdr.bitDepth
			if c >= lfColor {
				ecIdx := c - lfColor
				if ecIdx >= len(hdr.extraChannels) {
					continue
				}
				bd = hdr.extraChannels[ecIdx].BitDepth
			} else if lfColor == 1 {
				srcIdx = 0
			}
			if srcIdx >= len(lfBuf.planes) || len(lfBuf.planes[srcIdx]) < ch.w*ch.h {
				continue
			}
			srcP := lfBuf.planes[srcIdx]
			ch.data = make([]int32, ch.w*ch.h)
			for i := range ch.data {
				ch.data[i] = floatToModularInt(srcP[i], bd)
			}
			ch.decoded = true
		}
	}
	return nil
}

// validateUpsampledPatches 校验上采样帧含补丁时所有扩展通道的总上采样倍率是否均与主色通道一致
// 入参: patches 帧补丁列表, fh 当前帧头, hdr 码流头, numExtra 扩展通道数量
// 返回: error 扩展通道总上采样倍率与主色通道不匹配时返回格式错误
func validateUpsampledPatches(patches []patchEntry, fh *frameHeader, hdr *codestreamHeader, numExtra int) error {
	if len(patches) == 0 || fh.upsampling <= 1 {
		return nil
	}
	for e := range numExtra {
		if (uint64(fh.ecUpsampling[e]) << hdr.extraChannels[e].DimShift) != uint64(fh.upsampling) {
			return formatErr("patches", "patch extra channel upsampling mismatch")
		}
	}
	return nil
}

// readFrameHeaderAndTOCFromSource 从codestreamSource在偏移off处按需增量读取帧头与TOC目录，不读取帧载荷本体
// 入参: ctx 用于取消控制的Context, src 码流随机访问源, off 帧头起始逻辑偏移, hdr 码流头, isPreview 是否为内嵌预览帧, level 容器档次, opts 解码选项, invisPixels 累计不可见像素计数指针, reducedDS 目标降采样倍率（大于1时按降采样目标尺寸校验帧工作内存）
// 返回: *frameHeader 帧头, *frameTOC 帧目录, int 分组数, int LF分组数, int 分段总数, int64 载荷起始逻辑偏移, error 取消、超限或格式错误
func readFrameHeaderAndTOCFromSource(
	ctx context.Context,
	src *codestreamSource,
	off int64,
	hdr *codestreamHeader,
	isPreview bool,
	level uint8,
	opts DecodeOptions,
	invisPixels *uint64,
	reducedDS int,
) (*frameHeader, *frameTOC, int, int, int, int64, error) {
	if src == nil || off < 0 || off > src.length() {
		return nil, nil, 0, 0, 0, 0, formatErr("frame", "frame offset out of bounds")
	}
	rem := src.length() - off
	if rem == 0 {
		return nil, nil, 0, 0, 0, 0, formatErr("frame", "unexpected end of bitstream")
	}
	targetHdr := hdr
	if isPreview {
		ph := *hdr
		ph.width = hdr.preview.Width
		ph.height = hdr.preview.Height
		targetHdr = &ph
	}
	chunk := int64(4096)
	if src.data != nil {
		chunk = rem
	}
	for {
		if err := ctx.Err(); err != nil {
			return nil, nil, 0, 0, 0, 0, err
		}
		buf, err := src.readUpTo(ctx, off, chunk, opts.Limits)
		if err != nil {
			return nil, nil, 0, 0, 0, 0, err
		}
		br := newBitReader(buf)
		fh, perr := readFrameHeader(br, hdr, isPreview)
		if perr == nil {
			var tmpInvis uint64
			if opts.StrictLevel && invisPixels != nil {
				tmpInvis = *invisPixels
				if serr := validateStrictFrameLevel(targetHdr, fh, level, &tmpInvis); serr != nil {
					return nil, nil, 0, 0, 0, 0, serr
				}
			}
			var ng, nlfg, nsec int
			var lerr error
			if reducedDS > 1 {
				ng, nlfg, nsec, lerr = checkFrameLimitsReduced(opts.Limits, targetHdr, fh, reducedDS)
			} else {
				ng, nlfg, nsec, lerr = checkFrameLimits(opts.Limits, targetHdr, fh)
			}
			if lerr != nil {
				return nil, nil, 0, 0, 0, 0, lerr
			}
			toc, terr := readFrameTOCWithRemCtx(ctx, br, nsec, uint64(rem), opts.AllowPartialFiles, opts.Limits)
			if terr == nil {
				if opts.StrictLevel && invisPixels != nil {
					*invisPixels = tmpInvis
				}
				return fh, toc, ng, nlfg, nsec, off + int64(br.byteOffset()), nil
			}
			perr = terr
		}
		if int64(len(buf)) >= rem || errors.Is(perr, ErrLimit) || errors.Is(perr, ErrUnsupported) {
			return nil, nil, 0, 0, 0, 0, perr
		}
		needMore := br.overrun > 0 || br.remainingBits() <= 64 || errors.Is(perr, io.EOF) || errors.Is(perr, io.ErrUnexpectedEOF)
		if !needMore {
			var fe *FormatError
			if errors.As(perr, &fe) && fe.Detail == "unexpected end of bitstream" {
				needMore = true
			}
		}
		if !needMore {
			return nil, nil, 0, 0, 0, 0, perr
		}
		if chunk > rem/2 {
			chunk = rem
		} else {
			chunk *= 2
		}
	}
}

// skipPreviewFrameFromSource 从码流源按需跳过内嵌预览帧，仅读取预览帧头与TOC不读取其像素载荷
// 入参: ctx 用于取消控制的Context, src 码流源, off 预览帧起始偏移, hdr 码流头, level 容器档次, opts 解码选项
// 返回: int64 主帧起始逻辑偏移, bool 是否在AllowPartialFiles模式下遇截断, error 取消、超限或格式错误
func skipPreviewFrameFromSource(ctx context.Context, src *codestreamSource, off int64, hdr *codestreamHeader, level uint8, opts DecodeOptions) (int64, bool, error) {
	var prevInvis uint64
	_, ptoc, _, _, _, payloadOff, err := readFrameHeaderAndTOCFromSource(ctx, src, off, hdr, true, level, opts, &prevInvis, 0)
	if err != nil {
		if opts.AllowPartialFiles && canStopPartialOnErr(ctx, err) {
			return off, true, nil
		}
		return 0, false, err
	}
	avail := src.length() - payloadOff
	if avail < 0 || uint64(avail) < ptoc.totalLen {
		if opts.AllowPartialFiles {
			return src.length(), true, nil
		}
		return 0, false, formatErr("toc", "preview frame payload truncated")
	}
	return payloadOff + int64(ptoc.totalLen), false, nil
}

// checkFrameLimitsReduced 按降采样后的目标宽高校验像素数与估算工作内存上限，允许在全图超限时通过降采样安全解码
// 入参: limits 解码资源限制, hdr 码流头配置, fh 帧头配置, ds 目标降采样倍率
// 返回: int 分组总数, int LF分组总数, int TOC分段总数, error 尺寸非法、溢出或超限错误
func checkFrameLimitsReduced(limits Limits, hdr *codestreamHeader, fh *frameHeader, ds int) (numGroups, numLFGroups, numSections int, err error) {
	if fh.width == 0 || fh.height == 0 {
		return 0, 0, 0, formatErr("frame", "zero frame dimensions")
	}
	codedW, codedH := fh.codedSize()
	if codedW <= 0 || codedH <= 0 {
		return 0, 0, 0, formatErr("frame", "invalid coded frame dimensions")
	}
	effDS := max(1, ds)
	if fh.lfLevel > 0 {
		effDS = 1
	}
	tw := (uint64(fh.width) + uint64(effDS) - 1) / uint64(effDS)
	th := (uint64(fh.height) + uint64(effDS) - 1) / uint64(effDS)
	if err := checkLimitsPixels(limits, tw, th); err != nil {
		return 0, 0, 0, err
	}
	gd := uint64(fh.groupDim())
	gx := (uint64(codedW) + gd - 1) / gd
	gy := (uint64(codedH) + gd - 1) / gd
	maxIntU := uint64(int(^uint(0) >> 1))
	if gx > 0 && gy > maxIntU/gx {
		return 0, 0, 0, formatErr("frame", "group count overflow")
	}
	ng := gx * gy
	lfgd := gd * 8
	lfx := (uint64(codedW) + lfgd - 1) / lfgd
	lfy := (uint64(codedH) + lfgd - 1) / lfgd
	if lfx > 0 && lfy > maxIntU/lfx {
		return 0, 0, 0, formatErr("frame", "LF group count overflow")
	}
	nlfg := lfx * lfy
	var nsec uint64
	if ng == 1 && fh.passes.NumPasses == 1 {
		nsec = 1
	} else {
		np := uint64(fh.passes.NumPasses)
		if np > 0 && ng > (maxIntU-2-nlfg)/np {
			return 0, 0, 0, formatErr("frame", "section count overflow")
		}
		nsec = 2 + nlfg + ng*np
	}
	numChans := uint64(hdr.colorChannels() + len(hdr.extraChannels))
	if fh.doYCbCr || hdr.xybEncoded || fh.encoding == EncodingVarDCT {
		numChans = uint64(3 + len(hdr.extraChannels))
	}
	hiP, pixCount := bits.Mul64(tw, th)
	hiC, chBytes := bits.Mul64(numChans, 8)
	hiM, pixMem := bits.Mul64(pixCount, chBytes)
	hiS, secMem := bits.Mul64(nsec, 24)
	estMem, carry := bits.Add64(pixMem, secMem, 0)
	if hiP != 0 || hiC != 0 || hiM != 0 || hiS != 0 || carry != 0 {
		estMem = math.MaxUint64
	}
	if err := checkLimitsMemory(limits, estMem, "reduced frame working memory"); err != nil {
		return 0, 0, 0, err
	}
	return int(ng), int(nlfg), int(nsec), nil
}

// checkModularFrameLossless 检查Modular帧全局树及非全局树局部MA树叶节点乘数是否均为1，不解码像素数据
// 入参: ctx 取消控制Context, src 码流源, payloadOff 帧载荷起始偏移, toc 帧TOC分段信息, numSections 分段总数, numLFGroups 低频分组数, fh 帧头, hdr 码流头, opts 解码选项, level 容器档次
// 返回: bool 该帧是否严格无损, error 取消、语法或限额错误
func checkModularFrameLossless(ctx context.Context, src *codestreamSource, payloadOff int64, toc *frameTOC, numSections, numLFGroups int, fh *frameHeader, hdr *codestreamHeader, opts DecodeOptions, level uint8) (bool, error) {
	sec0, err := src.readRange(ctx, payloadOff+int64(toc.offsets[0]), int64(toc.sizes[0]), opts.Limits)
	if err != nil {
		return false, err
	}
	br := newBitReader(sec0)
	codedW, codedH := fh.codedSize()
	if fh.flags&FlagPatches != 0 {
		if _, err := decodePatchesCtx(ctx, br, hdr, codedW, codedH, opts.Limits); err != nil {
			return false, err
		}
	}
	if _, err := readLFChannelDequant(br); err != nil {
		return false, err
	}
	hasGlobalTree, err := br.readBool()
	if err != nil {
		return false, err
	}
	numCh := uint64(hdr.colorChannels() + len(hdr.extraChannels))
	maxNodes := min(uint64(1<<22), max(uint64(1024), uint64(codedW)*uint64(codedH)*numCh/16+1024))
	if opts.StrictLevel && level == 5 {
		maxNodes = min(maxNodes, uint64(1<<20))
	}
	effLim := normalizeLimits(opts.Limits)
	if limitActive(effLim.MaxMemoryBytes) {
		maxNodes = min(maxNodes, max(uint64(64), effLim.MaxMemoryBytes/32))
	}
	treeLossless := func(t *maTree) bool {
		for _, nd := range t.nodes {
			if nd.property < 0 && nd.multiplier != 1 {
				return false
			}
		}
		return true
	}
	if hasGlobalTree {
		tree, err := decodeMATreeCtx(ctx, br, int(maxNodes), opts.Limits)
		if err != nil {
			return false, err
		}
		ok := treeLossless(tree)
		tree.release()
		if !ok {
			return false, nil
		}
	}
	gmod := initGlobalModularImage(hdr, fh)
	if len(gmod.channels) > 0 {
		useGlobal, err := br.readBool()
		if err != nil {
			return false, err
		}
		if _, err := readWPHeader(br); err != nil {
			return false, err
		}
		nbTransforms, err := br.readU32(0, 0, 1, 0, 2, 4, 18, 8)
		if err != nil {
			return false, err
		}
		for range nbTransforms {
			tr, err := readModularTransform(br)
			if err != nil {
				return false, err
			}
			if err := applyTransformMeta(gmod, &tr); err != nil {
				return false, err
			}
		}
		gd := fh.groupDim()
		hasToDecode := false
		for i := range gmod.channels {
			ch := &gmod.channels[i]
			if ch.w == 0 || ch.h == 0 {
				ch.decoded = true
				continue
			}
			if i >= gmod.nbMetaChannels && (ch.w > gd || ch.h > gd) {
				break
			}
			ch.decoded = true
			hasToDecode = true
		}
		if hasToDecode && !useGlobal {
			tree, err := decodeMATreeCtx(ctx, br, int(min(maxNodes, uint64(1<<20))), opts.Limits)
			if err != nil {
				return false, err
			}
			ok := treeLossless(tree)
			tree.release()
			if !ok {
				return false, nil
			}
		}
	}
	if !hasGlobalTree && numSections > 1 {
		hasLFMod := false
		hasPassMod := false
		for i := gmod.nbMetaChannels; i < len(gmod.channels); i++ {
			ch := &gmod.channels[i]
			if ch.decoded || ch.hshift > 30 || ch.vshift > 30 {
				continue
			}
			if ch.hshift >= 3 && ch.vshift >= 3 {
				hasLFMod = true
			} else {
				hasPassMod = true
			}
		}
		hfGlobalSec := 1 + numLFGroups
		localLimit := int(min(maxNodes, uint64(1<<20)))
		for s := 1; s < numSections && s < len(toc.sizes); s++ {
			if s == hfGlobalSec || toc.sizes[s] == 0 {
				continue
			}
			if (s < hfGlobalSec && !hasLFMod) || (s > hfGlobalSec && !hasPassMod) {
				continue
			}
			if err := ctx.Err(); err != nil {
				return false, err
			}
			sec, rerr := src.readRange(ctx, payloadOff+int64(toc.offsets[s]), int64(toc.sizes[s]), opts.Limits)
			if rerr != nil {
				return false, rerr
			}
			sbr := newBitReader(sec)
			useGlobal, berr := sbr.readBool()
			if berr != nil {
				return false, berr
			}
			if _, werr := readWPHeader(sbr); werr != nil {
				return false, werr
			}
			nbTr, terr := sbr.readU32(0, 0, 1, 0, 2, 4, 18, 8)
			if terr != nil {
				return false, terr
			}
			for range nbTr {
				if _, rerr := readModularTransform(sbr); rerr != nil {
					return false, rerr
				}
			}
			if !useGlobal {
				tree, merr := decodeMATreeCtx(ctx, sbr, localLimit, opts.Limits)
				if merr != nil {
					return false, merr
				}
				ok := treeLossless(tree)
				tree.release()
				if !ok {
					return false, nil
				}
			}
		}
	}
	return true, nil
}

// decodeSingleFrameRegionSparse 在ReaderAt稀疏源模式下针对单帧全画布图像执行按需分组ROI解码，不读取未命中分组字节
// 入参: ctx 用于取消控制的Context, pc 容器解析结果, hdr 码流头, start 首帧偏移, opts 解码选项, rawROI 原始编码坐标系ROI, outROI 输出坐标系ROI
// 返回: *Raster 裁剪后的区域光栅, bool 是否命中单帧稀疏快路径, error 解码或超限错误
func decodeSingleFrameRegionSparse(ctx context.Context, pc *parsedContainer, hdr *codestreamHeader, start int64, opts DecodeOptions, rawROI, outROI *image.Rectangle) (*Raster, bool, error) {
	lvl := pc.level
	if lvl == 0 {
		lvl = 5
	}
	pos := start
	var initInvis uint64
	if hdr.havePreview {
		nextOff, truncated, err := skipPreviewFrameFromSource(ctx, pc.source, pos, hdr, lvl, opts)
		if err != nil {
			return nil, false, err
		}
		if truncated {
			return nil, false, formatErr("decoder", "codestream produced no visible frames")
		}
		pos = nextOff
		initInvis = 1
	}
	var invisPixels uint64
	fh, toc, ng, nlfg, nsec, payloadOff, err := readFrameHeaderAndTOCFromSource(ctx, pc.source, pos, hdr, false, lvl, opts, &invisPixels, 0)
	if err != nil {
		return nil, false, err
	}
	if !fh.isLast || fh.frameType != FrameRegular || fh.lfLevel > 0 || !fh.normalFrame || fh.flags&FlagUseLFFrame != 0 {
		return nil, false, nil
	}
	st := decodeSessionState{
		visFrameIdx:   1,
		invisFrameIdx: initInvis,
		strictLevel:   lvl,
	}
	r, err := decodeSingleFrameWithSource(ctx, nil, pc.source, payloadOff, fh, toc, ng, nlfg, nsec, hdr, &st, opts, rawROI, outROI)
	if err != nil {
		return nil, false, err
	}
	return r, r != nil, nil
}

// decodeReducedFast 按目标降采样倍率执行低内存真降采样快速路径（支持LF帧阶梯、VarDCT 1/8 DC直出、VarDCT 1/4与1/2低阶IDCT、Modular Squeeze中途截断及帧自带上采样跳过）
// 入参: ctx 用于取消控制的Context, pc 容器解析结果, hdr 码流头, start 首帧逻辑偏移, opts 解码选项, downsampling 目标2的幂降采样倍率（大于等于2）
// 返回: *Raster 降采样输出光栅, bool 是否成功命中快速路径, error 取消、超限或解码错误
func decodeReducedFast(ctx context.Context, pc *parsedContainer, hdr *codestreamHeader, start int64, opts DecodeOptions, downsampling int) (*Raster, bool, error) {
	lvl := pc.level
	if lvl == 0 {
		lvl = 5
	}
	pos := start
	if hdr.havePreview {
		nextOff, truncated, err := skipPreviewFrameFromSource(ctx, pc.source, pos, hdr, lvl, opts)
		if err != nil {
			return nil, false, err
		}
		if truncated {
			return nil, false, formatErr("decoder", "codestream produced no visible frames")
		}
		pos = nextOff
	}
	var invisPixels uint64
	fh, toc, ng, nlfg, nsec, payloadOff, err := readFrameHeaderAndTOCFromSource(ctx, pc.source, pos, hdr, false, lvl, opts, &invisPixels, downsampling)
	if err != nil {
		return nil, false, err
	}
	if fh.frameType == FrameLF && fh.lfLevel >= 1 && fh.lfLevel <= 4 {
		lfFactor := 1 << (3 * fh.lfLevel)
		if lfFactor <= downsampling && len(hdr.extraChannels) == 0 {
			scanPos := payloadOff + int64(toc.totalLen)
			canUseLF := false
			var scanInvis uint64
			for range 4 {
				fh2, toc2, _, _, _, pOff2, nerr := readFrameHeaderAndTOCFromSource(ctx, pc.source, scanPos, hdr, false, lvl, opts, &scanInvis, downsampling)
				if nerr != nil {
					break
				}
				if fh2.frameType == FrameLF && fh2.lfLevel >= 1 && fh2.lfLevel < fh.lfLevel {
					scanPos = pOff2 + int64(toc2.totalLen)
					continue
				}
				mainUp := max(1, int(fh2.upsampling))
				canUseLF = fh2.isLast && fh2.frameType == FrameRegular && fh2.lfLevel == 0 && fh2.normalFrame &&
					fh2.x0 == 0 && fh2.y0 == 0 && fh2.width == hdr.width && fh2.height == hdr.height &&
					fh2.flags&(FlagPatches|FlagSplines|FlagNoise) == 0 && fh2.flags&FlagUseLFFrame != 0 && fh2.blendingInfo.Mode == BlendReplace &&
					lfFactor*mainUp <= downsampling
				break
			}
			if canUseLF {
				avail := max(int64(0), pc.source.length()-payloadOff)
				readLen := int64(toc.totalLen)
				if opts.AllowPartialFiles && uint64(avail) < toc.totalLen {
					readLen = avail
				}
				lfPayload, rerr := pc.source.readRange(ctx, payloadOff, readLen, opts.Limits)
				if rerr != nil {
					return nil, false, rerr
				}
				lfOpts := opts
				lfOpts.Downsampling = 0
				lfOpts.MaxPasses = 0
				st := decodeSessionState{strictLevel: lvl}
				if _, derr := decodeSingleFrame(ctx, lfPayload, fh, toc, ng, nlfg, nsec, hdr, &st, lfOpts, nil, nil); derr != nil {
					return nil, false, derr
				}
				lfBuf := st.lfFrames[fh.lfLevel-1]
				if lfBuf != nil && len(lfBuf.planes) >= lfBuf.numColor {
					r, ferr := finalizeReducedPlanes(ctx, lfBuf.planes, lfBuf.width, lfBuf.height, lfBuf.numColor, lfBuf.doYCbCr, hdr, opts)
					if ferr != nil {
						return nil, false, ferr
					}
					wantW := (int(hdr.width) + downsampling - 1) / downsampling
					wantH := (int(hdr.height) + downsampling - 1) / downsampling
					if !opts.KeepOrientation && !opts.Uncoalesced && hdr.orientation >= OrientationTranspose {
						wantW, wantH = wantH, wantW
					}
					if r.Width != wantW || r.Height != wantH {
						r, err = resizeRasterArea(r, wantW, wantH, opts.Limits)
						if err != nil {
							return nil, false, err
						}
					}
					return r, true, nil
				}
			}
		}
		return nil, false, nil
	}
	allECReplace := true
	for _, ebi := range fh.ecBlendingInfo {
		if ebi.Mode != BlendReplace {
			allECReplace = false
			break
		}
	}
	singleRegular := fh.isLast && fh.frameType == FrameRegular && fh.lfLevel == 0 && fh.normalFrame &&
		fh.x0 == 0 && fh.y0 == 0 && fh.width == hdr.width && fh.height == hdr.height &&
		fh.flags&(FlagPatches|FlagSplines|FlagNoise|FlagUseLFFrame) == 0 && fh.blendingInfo.Mode == BlendReplace && allECReplace
	if !singleRegular {
		return nil, false, nil
	}
	upFactor := max(1, int(fh.upsampling))
	if upFactor > downsampling {
		return nil, false, nil
	}
	effDS := downsampling / upFactor
	codedW, codedH := fh.codedSize()
	payloadLen := uint64(0)
	if pc.source.length() > payloadOff {
		payloadLen = uint64(pc.source.length() - payloadOff)
	}
	sectionAvailable := func(secIdx int) bool {
		off := toc.offsets[secIdx]
		sz := uint64(toc.sizes[secIdx])
		return off <= payloadLen && sz <= payloadLen-off
	}
	getBRCtx := func(rctx context.Context, secIdx int) (*bitReader, error) {
		off := toc.offsets[secIdx]
		sz := uint64(toc.sizes[secIdx])
		if off > payloadLen {
			return newBitReader(nil), nil
		}
		end := min(payloadLen, off+sz)
		buf, rerr := pc.source.readRange(rctx, payloadOff+int64(off), int64(end-off), opts.Limits)
		if rerr != nil {
			return nil, rerr
		}
		return newBitReader(buf), nil
	}
	singleSection := nsec == 1
	var sharedBR *bitReader
	if singleSection {
		sharedBR, err = getBRCtx(ctx, 0)
		if err != nil {
			return nil, false, err
		}
	}
	nextBR := func(secIdx int) (*bitReader, error) {
		if singleSection {
			return sharedBR, nil
		}
		return getBRCtx(ctx, secIdx)
	}
	if !singleSection && !sectionAvailable(0) {
		return nil, false, formatErr("frame", "truncated LFGlobal section")
	}
	lfGlobalBR, err := nextBR(0)
	if err != nil {
		return nil, false, err
	}
	lfDequant, err := readLFChannelDequant(lfGlobalBR)
	if err != nil {
		return nil, false, err
	}
	var vd *vardctFrameData
	if fh.encoding == EncodingVarDCT {
		q, err := readQuantizer(lfGlobalBR)
		if err != nil {
			return nil, false, err
		}
		bctx, err := readBlockCtxMap(lfGlobalBR)
		if err != nil {
			return nil, false, err
		}
		corr, err := readLFChannelCorr(lfGlobalBR)
		if err != nil {
			return nil, false, err
		}
		vd = initVarDCTFrameData(fh, lfDequant, q, bctx, corr)
		defer vd.release()
	}
	hasGlobalTree, err := lfGlobalBR.readBool()
	if err != nil {
		return nil, false, err
	}
	var globalTree *maTree
	if hasGlobalTree {
		numCh := uint64(hdr.colorChannels() + len(hdr.extraChannels))
		if fh.doYCbCr || hdr.xybEncoded || fh.encoding == EncodingVarDCT {
			numCh = uint64(3 + len(hdr.extraChannels))
		}
		maxNodes := min(uint64(1<<22), max(uint64(1024), uint64(codedW)*uint64(codedH)*numCh/16+1024))
		if opts.StrictLevel && lvl == 5 {
			maxNodes = min(maxNodes, uint64(1<<20))
		}
		effLim := normalizeLimits(opts.Limits)
		if limitActive(effLim.MaxMemoryBytes) {
			maxNodes = min(maxNodes, max(uint64(64), effLim.MaxMemoryBytes/32))
		}
		globalTree, err = decodeMATreeCtx(ctx, lfGlobalBR, int(maxNodes), opts.Limits)
		if err != nil {
			return nil, false, err
		}
		defer globalTree.release()
	}
	gmod := initGlobalModularImage(hdr, fh)
	gmod.usePool = true
	defer gmod.releasePoolBufs()
	if err := decodeModularSubstreamCtx(ctx, lfGlobalBR, gmod, globalTree, 0, fh.groupDim(), false, opts.Limits); err != nil {
		return nil, false, err
	}
	numExtra := len(hdr.extraChannels)
	if vd != nil {
		vdDS := effDS
		if vdDS >= 8 {
			vdDS = 8
		}
		extraMinShift := 0
		if numExtra > 0 && vdDS >= 2 {
			ecHasSqueeze := false
			ecHasDeltaPal := false
			for _, tr := range gmod.transforms {
				if tr.id == modTransformSqueeze {
					ecHasSqueeze = true
				}
				if tr.id == modTransformPalette && (tr.nbDeltas > 0 || tr.dPred != 0) {
					ecHasDeltaPal = true
				}
			}
			if ecHasSqueeze && !ecHasDeltaPal {
				extraMinShift = min(3, bits.TrailingZeros(uint(vdDS)))
			}
		}
		if singleSection {
			if err := decodeVarDCTLFGroupCtx(ctx, sharedBR, vd, gmod, globalTree, fh, 0, nlfg, opts.Limits); err != nil {
				return nil, false, err
			}
		} else {
			if nlfg > 1 {
				preallocModularLFChannels(gmod)
			}
			if err := runWorkers(ctx, opts.Workers, nlfg, func(runCtx context.Context, lfg int) error {
				if err := runCtx.Err(); err != nil {
					return err
				}
				if !sectionAvailable(1 + lfg) {
					if opts.AllowPartialFiles {
						return nil
					}
					return formatErr("frame", "truncated LF group section")
				}
				lbr, berr := getBRCtx(runCtx, 1+lfg)
				if berr != nil {
					return berr
				}
				if err := decodeVarDCTLFGroupCtx(runCtx, lbr, vd, gmod, globalTree, fh, lfg, nlfg, opts.Limits); err != nil && (!opts.AllowPartialFiles || errors.Is(err, ErrLimit) || runCtx.Err() != nil) {
					return err
				}
				return nil
			}); err != nil {
				return nil, false, err
			}
		}
		for i := gmod.nbMetaChannels; i < len(gmod.channels); i++ {
			if gmod.channels[i].hshift >= 3 && gmod.channels[i].vshift >= 3 {
				if gmod.channels[i].data == nil {
					allocModularChannel(gmod, &gmod.channels[i], true)
				}
				gmod.channels[i].decoded = true
			}
		}
		applyAdaptiveLFSmoothing(vd, fh)
		maxPasses := 0
		if vdDS < 8 {
			passOpts := opts
			passOpts.Downsampling = uint32(vdDS)
			maxPasses = resolveMaxPasses(fh, passOpts, true)
			if maxPasses == 0 {
				maxPasses = 1
			}
		}
		if numExtra > 0 {
			reqExtraPasses := requiredPassesForModular(fh, gmod, extraMinShift)
			if reqExtraPasses > maxPasses {
				maxPasses = reqExtraPasses
			}
		}
		if maxPasses > 0 {
			if singleSection {
				if err := readVarDCTHFGlobal(ctx, sharedBR, vd, globalTree, fh, ng, nlfg, opts.Limits); err != nil {
					if !opts.AllowPartialFiles || errors.Is(err, ErrLimit) || ctx.Err() != nil {
						return nil, false, err
					}
				} else {
					if err := decodeVarDCTPassGroup(sharedBR, vd, fh, 0, 0); err != nil && !opts.AllowPartialFiles {
						return nil, false, err
					}
					if numExtra > 0 {
						if err := decodeModularGroupCtx(ctx, sharedBR, gmod, globalTree, fh, 0, 0, ng, nlfg, opts.Limits); err != nil && (!opts.AllowPartialFiles || errors.Is(err, ErrLimit) || ctx.Err() != nil) {
							return nil, false, err
						}
					}
				}
			} else {
				hfReady := true
				if !sectionAvailable(1 + nlfg) {
					if !opts.AllowPartialFiles {
						return nil, false, formatErr("frame", "truncated HFGlobal section")
					}
					hfReady = false
				} else if hfBR, berr := nextBR(1 + nlfg); berr != nil {
					return nil, false, berr
				} else if err := readVarDCTHFGlobal(ctx, hfBR, vd, globalTree, fh, ng, nlfg, opts.Limits); err != nil {
					if !opts.AllowPartialFiles || errors.Is(err, ErrLimit) || ctx.Err() != nil {
						return nil, false, err
					}
					hfReady = false
				}
				for i := gmod.nbMetaChannels; i < len(gmod.channels); i++ {
					if !gmod.channels[i].decoded && gmod.channels[i].data == nil {
						allocModularChannel(gmod, &gmod.channels[i], true)
					}
				}
				for p := range maxPasses {
					if err := ctx.Err(); err != nil {
						return nil, false, err
					}
					passBase := 2 + nlfg + p*ng
					if err := runWorkers(ctx, opts.Workers, ng, func(runCtx context.Context, g int) error {
						if err := runCtx.Err(); err != nil {
							return err
						}
						if !sectionAvailable(passBase + g) {
							if opts.AllowPartialFiles {
								return nil
							}
							return formatErr("frame", "truncated pass group section")
						}
						pbr, berr := getBRCtx(runCtx, passBase+g)
						if berr != nil {
							return berr
						}
						if hfReady {
							if err := decodeVarDCTPassGroup(pbr, vd, fh, p, g); err != nil && !opts.AllowPartialFiles {
								return err
							}
						}
						if numExtra > 0 {
							if err := decodeModularGroupCtx(runCtx, pbr, gmod, globalTree, fh, p, g, ng, nlfg, opts.Limits); err != nil && (!opts.AllowPartialFiles || errors.Is(err, ErrLimit) || runCtx.Err() != nil) {
								return err
							}
						}
						return nil
					}); err != nil {
						return nil, false, err
					}
				}
			}
		}
		var colorPlanes [][]float32
		var dw, dh int
		if vdDS <= 1 {
			vp, vws, vhs, rerr := reconstructVarDCTPlanesROI(ctx, vd, fh, hdr, opts.Workers, nil)
			if rerr != nil {
				return nil, false, rerr
			}
			vd.releaseCoeffs()
			if fh.doYCbCr {
				applyJPEGUpsampling(vp, vws, vhs, fh.jpegUpsampling, codedW, codedH)
			}
			if fh.restoration.Gaborish || fh.restoration.EPFIters > 0 {
				applyGaborish(vp[:3], codedW, codedH, fh.restoration, opts.Workers)
				if fh.restoration.EPFIters > 0 {
					applyEPF(vp[:3], codedW, codedH, fh.restoration, true, vd.sigmaMap, vd.blocksW, opts.Workers)
				}
			}
			vd.sigmaMap = nil
			colorPlanes = vp
			dw, dh = codedW, codedH
		} else {
			vp, rw, rh, rerr := reconstructVarDCTPlanesReduced(ctx, vd, fh, hdr, opts.Workers, vdDS)
			if rerr != nil {
				return nil, false, rerr
			}
			vd.release()
			colorPlanes = vp
			dw, dh = rw, rh
		}
		allPlanes := make([][]float32, 3+numExtra)
		copy(allPlanes[:3], colorPlanes)
		if numExtra > 0 {
			for i := range gmod.channels {
				if gmod.channels[i].data == nil && gmod.channels[i].w > 0 && gmod.channels[i].h > 0 {
					allocModularChannel(gmod, &gmod.channels[i], true)
				}
			}
			if err := applyInverseTransformsReduced(gmod, extraMinShift); err != nil {
				if extraMinShift > 0 {
					return nil, false, nil
				}
				return nil, false, err
			}
			for e := range numExtra {
				if e >= len(gmod.channels) {
					return nil, false, formatErr("modular", "decoded extra channel count too small")
				}
				ch := &gmod.channels[e]
				if ch.w != dw || ch.h != dh {
					epBuf := getFilterBuf(ch.w * ch.h)
					convertModularIntPlaneToFloatInto(epBuf.data, ch.data, hdr.extraChannels[e].BitDepth)
					allPlanes[3+e] = downsamplePlaneArea(epBuf.data, ch.w, ch.h, dw, dh)
					putFilterBuf(epBuf)
					continue
				}
				ep := make([]float32, ch.w*ch.h)
				convertModularIntPlaneToFloatInto(ep, ch.data, hdr.extraChannels[e].BitDepth)
				allPlanes[3+e] = ep
			}
			gmod.releasePoolBufs()
			gmod.channels = nil
		}
		r, ferr := finalizeReducedPlanes(ctx, allPlanes, dw, dh, 3, fh.doYCbCr, hdr, opts)
		if ferr != nil {
			return nil, false, ferr
		}
		wantW := (int(hdr.width) + downsampling - 1) / downsampling
		wantH := (int(hdr.height) + downsampling - 1) / downsampling
		if !opts.KeepOrientation && !opts.Uncoalesced && hdr.orientation >= OrientationTranspose {
			wantW, wantH = wantH, wantW
		}
		if r.Width != wantW || r.Height != wantH {
			r, err = resizeRasterArea(r, wantW, wantH, opts.Limits)
			if err != nil {
				return nil, false, err
			}
		}
		return r, true, nil
	}
	hasSqueeze := false
	hasPalette := false
	hasDeltaPal := false
	for _, tr := range gmod.transforms {
		if tr.id == modTransformSqueeze {
			hasSqueeze = true
		}
		if tr.id == modTransformPalette {
			hasPalette = true
			if tr.nbDeltas > 0 || tr.dPred != 0 {
				hasDeltaPal = true
			}
		}
	}
	if !hasSqueeze && upFactor < downsampling {
		return nil, false, nil
	}
	if hasDeltaPal || (hasPalette && hasSqueeze && effDS >= 2) {
		return nil, false, nil
	}
	minShift := 0
	if hasSqueeze && effDS >= 2 {
		minShift = min(3, bits.TrailingZeros(uint(effDS)))
	}
	if minShift > 0 && !canApplyInverseTransformsReduced(gmod, minShift, hdr.xybEncoded) {
		return nil, false, nil
	}
	var lfGroupErr error
	if singleSection {
		if err := decodeModularLFGroupCtx(ctx, sharedBR, gmod, globalTree, fh, 0, nlfg, opts.Limits); err != nil {
			if !opts.AllowPartialFiles || errors.Is(err, ErrLimit) || ctx.Err() != nil {
				return nil, false, err
			}
			lfGroupErr = err
		}
	} else {
		if nlfg > 1 {
			preallocModularLFChannels(gmod)
		}
		if err := runWorkers(ctx, opts.Workers, nlfg, func(runCtx context.Context, lfg int) error {
			if err := runCtx.Err(); err != nil {
				return err
			}
			if !sectionAvailable(1 + lfg) {
				if opts.AllowPartialFiles {
					return nil
				}
				return formatErr("frame", "truncated LF group section")
			}
			lbr, berr := getBRCtx(runCtx, 1+lfg)
			if berr != nil {
				return berr
			}
			if err := decodeModularLFGroupCtx(runCtx, lbr, gmod, globalTree, fh, lfg, nlfg, opts.Limits); err != nil && (!opts.AllowPartialFiles || errors.Is(err, ErrLimit) || runCtx.Err() != nil) {
				return err
			}
			return nil
		}); err != nil {
			return nil, false, err
		}
	}
	for i := gmod.nbMetaChannels; i < len(gmod.channels); i++ {
		if gmod.channels[i].hshift >= 3 && gmod.channels[i].vshift >= 3 {
			if gmod.channels[i].data == nil {
				allocModularChannel(gmod, &gmod.channels[i], true)
			}
			gmod.channels[i].decoded = true
		}
	}
	maxPasses := requiredPassesForModular(fh, gmod, minShift)
	if singleSection {
		if lfGroupErr == nil && maxPasses > 0 {
			if err := decodeModularGroupCtx(ctx, sharedBR, gmod, globalTree, fh, 0, 0, ng, nlfg, opts.Limits); err != nil && (!opts.AllowPartialFiles || errors.Is(err, ErrLimit) || ctx.Err() != nil) {
				return nil, false, err
			}
		}
	} else if maxPasses > 0 {
		for i := gmod.nbMetaChannels; i < len(gmod.channels); i++ {
			if !gmod.channels[i].decoded && gmod.channels[i].data == nil {
				allocModularChannel(gmod, &gmod.channels[i], true)
			}
		}
		for p := range maxPasses {
			if err := ctx.Err(); err != nil {
				return nil, false, err
			}
			passBase := 2 + nlfg + p*ng
			if err := runWorkers(ctx, opts.Workers, ng, func(runCtx context.Context, g int) error {
				if err := runCtx.Err(); err != nil {
					return err
				}
				if !sectionAvailable(passBase + g) {
					if opts.AllowPartialFiles {
						return nil
					}
					return formatErr("frame", "truncated pass group section")
				}
				pbr, berr := getBRCtx(runCtx, passBase+g)
				if berr != nil {
					return berr
				}
				if err := decodeModularGroupCtx(runCtx, pbr, gmod, globalTree, fh, p, g, ng, nlfg, opts.Limits); err != nil && (!opts.AllowPartialFiles || errors.Is(err, ErrLimit) || runCtx.Err() != nil) {
					return err
				}
				return nil
			}); err != nil {
				return nil, false, err
			}
		}
	}
	for i := range gmod.channels {
		if gmod.channels[i].data == nil && gmod.channels[i].w > 0 && gmod.channels[i].h > 0 {
			allocModularChannel(gmod, &gmod.channels[i], true)
		}
	}
	if err := applyInverseTransformsReduced(gmod, minShift); err != nil {
		if minShift > 0 {
			return nil, false, nil
		}
		return nil, false, err
	}
	numColor := hdr.colorChannels()
	if fh.doYCbCr || hdr.xybEncoded {
		numColor = 3
	}
	if len(gmod.channels) < numColor+numExtra {
		return nil, false, formatErr("modular", "decoded channel count too small")
	}
	dw, dh := gmod.channels[0].w, gmod.channels[0].h
	for c := 1; c < numColor; c++ {
		if gmod.channels[c].w > dw {
			dw = gmod.channels[c].w
		}
		if gmod.channels[c].h > dh {
			dh = gmod.channels[c].h
		}
	}
	allPlanes := make([][]float32, numColor+numExtra)
	if hdr.xybEncoded {
		n := dw * dh
		yCh := gmod.channels[0].data
		xCh := gmod.channels[1].data
		bCh := gmod.channels[2].data
		if gmod.channels[1].w != dw || gmod.channels[1].h != dh || gmod.channels[2].w != dw || gmod.channels[2].h != dh || len(yCh) < n || len(xCh) < n || len(bCh) < n {
			return nil, false, nil
		}
		px, py, pb := make([]float32, n), make([]float32, n), make([]float32, n)
		mx, my, mb := lfDequant[0], lfDequant[1], lfDequant[2]
		for i := range n {
			yv := float32(yCh[i])
			px[i] = float32(xCh[i]) * mx
			py[i] = yv * my
			pb[i] = (float32(bCh[i]) + yv) * mb
		}
		allPlanes[0], allPlanes[1], allPlanes[2] = px, py, pb
	} else {
		for c := range numColor {
			ch := &gmod.channels[c]
			if ch.w != dw || ch.h != dh {
				pBuf := getFilterBuf(ch.w * ch.h)
				if fh.doYCbCr && !hdr.bitDepth.FloatSample {
					convertModularSignedIntRangeToFloat(pBuf.data, ch.data, hdr.bitDepth)
				} else {
					convertModularIntPlaneToFloatInto(pBuf.data, ch.data, hdr.bitDepth)
				}
				allPlanes[c] = downsamplePlaneArea(pBuf.data, ch.w, ch.h, dw, dh)
				putFilterBuf(pBuf)
				continue
			}
			p := make([]float32, ch.w*ch.h)
			if fh.doYCbCr && !hdr.bitDepth.FloatSample {
				convertModularSignedIntRangeToFloat(p, ch.data, hdr.bitDepth)
			} else {
				convertModularIntPlaneToFloatInto(p, ch.data, hdr.bitDepth)
			}
			allPlanes[c] = p
		}
	}
	for e := range numExtra {
		ch := &gmod.channels[numColor+e]
		if ch.w != dw || ch.h != dh {
			pBuf := getFilterBuf(ch.w * ch.h)
			convertModularIntPlaneToFloatInto(pBuf.data, ch.data, hdr.extraChannels[e].BitDepth)
			allPlanes[numColor+e] = downsamplePlaneArea(pBuf.data, ch.w, ch.h, dw, dh)
			putFilterBuf(pBuf)
			continue
		}
		p := make([]float32, ch.w*ch.h)
		convertModularIntPlaneToFloatInto(p, ch.data, hdr.extraChannels[e].BitDepth)
		allPlanes[numColor+e] = p
	}
	gmod.releasePoolBufs()
	gmod.channels = nil
	r, ferr := finalizeReducedPlanes(ctx, allPlanes, dw, dh, numColor, fh.doYCbCr, hdr, opts)
	if ferr != nil {
		return nil, false, ferr
	}
	wantW := (int(hdr.width) + downsampling - 1) / downsampling
	wantH := (int(hdr.height) + downsampling - 1) / downsampling
	if !opts.KeepOrientation && !opts.Uncoalesced && hdr.orientation >= OrientationTranspose {
		wantW, wantH = wantH, wantW
	}
	if r.Width != wantW || r.Height != wantH {
		r, err = resizeRasterArea(r, wantW, wantH, opts.Limits)
		if err != nil {
			return nil, false, err
		}
	}
	return r, true, nil
}

// finalizeReducedPlanes 对真降采样得到的低分辨率通道平面依次执行XYB/YCbCr色彩变换、专色叠加、目标色彩空间与方向变换
// 入参: ctx 用于取消控制的Context, planes 低分辨率通道平面切片, w 平面宽度, h 平面高度, numColor 主色通道数, doYCbCr 是否为YCbCr编码, hdr 码流头配置, opts 解码选项
// 返回: *Raster 最终输出的高精度低分辨率光栅, error 取消或外部CMS转换错误
func finalizeReducedPlanes(ctx context.Context, planes [][]float32, w, h, numColor int, doYCbCr bool, hdr *codestreamHeader, opts DecodeOptions) (*Raster, error) {
	numExtra := len(hdr.extraChannels)
	spotRendered := false
	if hdr.xybEncoded {
		applyXYBToLinearTarget(planes, hdr)
		if hdr.colorEncoding.ColorSpace == ColorSpaceGray {
			nextPlanes := make([][]float32, 1+numExtra)
			nextPlanes[0] = planes[0]
			copy(nextPlanes[1:], planes[3:])
			planes = nextPlanes
			numColor = 1
		}
		if opts.RenderSpotColor && !hdr.colorEncoding.WantICC {
			renderSpotColors(planes, hdr, true)
			spotRendered = true
		}
		applyTargetTransferOETF(planes, hdr)
	} else if doYCbCr {
		ycbcrToRGB(planes[0], planes[1], planes[2])
	}
	if !hdr.xybEncoded && hdr.colorEncoding.ColorSpace == ColorSpaceGray && numColor == 3 {
		nextPlanes := make([][]float32, 1+numExtra)
		nextPlanes[0] = planes[0]
		copy(nextPlanes[1:], planes[3:])
		planes = nextPlanes
		numColor = 1
	}
	isLinear := hdr.xybEncoded && hdr.colorEncoding.WantICC
	if opts.RenderSpotColor && !spotRendered {
		renderSpotColors(planes, hdr, isLinear)
	}
	outPlanes, outCE, outICC, outColorCh, outExtra, _, err := finalizeColorAndPremul(ctx, planes, nil, hdr, opts, isLinear)
	if err != nil {
		return nil, err
	}
	outW, outH := w, h
	if !opts.KeepOrientation && !opts.Uncoalesced && hdr.orientation > OrientationIdentity {
		for i := range outPlanes {
			outPlanes[i], outW, outH = applyOrientationPlane(outPlanes[i], w, h, hdr.orientation)
		}
	}
	return &Raster{
		Width:              outW,
		Height:             outH,
		ColorChannels:      outColorCh,
		BitDepth:           hdr.bitDepth,
		ColorEncoding:      outCE,
		ICCProfile:         outICC,
		ToneMapping:        hdr.toneMapping,
		OpsinInverseMatrix: hdr.opsinMatrix,
		ExtraChannels:      outExtra,
		Planes:             outPlanes,
	}, nil
}

// downsamplePlaneArea 对单通道浮点平面执行面积平均或双线性缩放至目标宽高
// 入参: src 源平面数据, srcW 源宽度, srcH 源高度, dstW 目标宽度, dstH 目标高度
// 返回: []float32 缩放后的目标浮点平面
func downsamplePlaneArea(src []float32, srcW, srcH, dstW, dstH int) []float32 {
	if dstW <= 0 || dstH <= 0 || srcW <= 0 || srcH <= 0 {
		return nil
	}
	if srcW == dstW && srcH == dstH {
		return append([]float32(nil), src...)
	}
	dst := make([]float32, dstW*dstH)
	if srcW >= dstW && srcH >= dstH {
		sxRatio := float64(srcW) / float64(dstW)
		syRatio := float64(srcH) / float64(dstH)
		x0s := make([]int, dstW)
		x1s := make([]int, dstW)
		for x := range dstW {
			x0 := int(math.Floor(float64(x) * sxRatio))
			x1 := int(math.Ceil(float64(x+1) * sxRatio))
			if x1 <= x0 {
				x1 = x0 + 1
			}
			if x1 > srcW {
				x1 = srcW
			}
			x0s[x] = x0
			x1s[x] = x1
		}
		for y := range dstH {
			y0 := int(math.Floor(float64(y) * syRatio))
			y1 := int(math.Ceil(float64(y+1) * syRatio))
			if y1 <= y0 {
				y1 = y0 + 1
			}
			if y1 > srcH {
				y1 = srcH
			}
			dRow := dst[y*dstW:]
			for x := range dstW {
				x0 := x0s[x]
				x1 := x1s[x]
				var sum float64
				cnt := 0
				for sy := y0; sy < y1; sy++ {
					sRow := src[sy*srcW:]
					for sx := x0; sx < x1; sx++ {
						sum += float64(sRow[sx])
						cnt++
					}
				}
				if cnt > 0 {
					dRow[x] = float32(sum / float64(cnt))
				}
			}
		}
		return dst
	}
	return upsampleBilinearPlane(src, srcW, srcH, dstW, dstH)
}

// downsampleRaster 将已有高精度Raster按给定降采样倍率缩放到目标缩小尺寸
// 入参: src 源光栅图像, ds 降采样倍率, limits 资源上限配置
// 返回: *Raster 缩小后的高精度光栅, error 超限或非法光栅错误
func downsampleRaster(src *Raster, ds int, limits Limits) (*Raster, error) {
	if src == nil || src.Width <= 0 || src.Height <= 0 {
		return nil, formatErr("decoder", "invalid raster")
	}
	if ds <= 1 {
		return src, nil
	}
	dstW := (src.Width + ds - 1) / ds
	dstH := (src.Height + ds - 1) / ds
	return resizeRasterArea(src, dstW, dstH, limits)
}

// resizeRasterArea 将已有高精度Raster按面积平均或双线性插值缩放到指定目标宽高
// 入参: src 源光栅图像, dstW 目标宽度, dstH 目标高度, limits 资源上限配置
// 返回: *Raster 缩放后的高精度光栅, error 超限或非法光栅错误
func resizeRasterArea(src *Raster, dstW, dstH int, limits Limits) (*Raster, error) {
	if src == nil || src.Width <= 0 || src.Height <= 0 || dstW <= 0 || dstH <= 0 {
		return nil, formatErr("decoder", "invalid raster dimensions")
	}
	if src.Width == dstW && src.Height == dstH {
		return src, nil
	}
	if err := checkLimitsPixels(limits, uint64(dstW), uint64(dstH)); err != nil {
		return nil, err
	}
	nPix := src.Width * src.Height
	srcPlanes := src.floatPlanes(nPix)
	if err := checkLimitsMemory(limits, uint64(dstW)*uint64(dstH)*uint64(len(srcPlanes))*4, "downsampled raster buffer"); err != nil {
		return nil, err
	}
	outPlanes := make([][]float32, len(srcPlanes))
	for c, p := range srcPlanes {
		if len(p) >= nPix {
			outPlanes[c] = downsamplePlaneArea(p, src.Width, src.Height, dstW, dstH)
		} else {
			outPlanes[c] = make([]float32, dstW*dstH)
		}
	}
	return &Raster{
		Width:              dstW,
		Height:             dstH,
		ColorChannels:      src.ColorChannels,
		BitDepth:           src.BitDepth,
		ColorEncoding:      src.ColorEncoding,
		ICCProfile:         append([]byte(nil), src.ICCProfile...),
		ToneMapping:        src.ToneMapping,
		OpsinInverseMatrix: src.OpsinInverseMatrix,
		ExtraChannels:      append([]ExtraChannelInfo(nil), src.ExtraChannels...),
		Planes:             outPlanes,
	}, nil
}

// Close 关闭解码器并释放内部引用
// 返回: error 始终返回nil
func (d *Decoder) Close() error {
	if d == nil {
		return nil
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	d.closed = true
	d.container = nil
	d.header = nil
	d.info = Info{}
	return nil
}

// Info 返回已解析的图像与容器元信息
// 返回: Info 图像与容器元信息
func (d *Decoder) Info() Info {
	if d == nil {
		return Info{}
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed {
		return Info{}
	}
	return cloneInfo(d.info)
}

// Config 返回标准库image.Config摘要
// 返回: image.Config 包含颜色模型与显示尺寸的图像配置
func (d *Decoder) Config() image.Config {
	if d == nil {
		return image.Config{}
	}
	d.mu.Lock()
	closed := d.closed
	hdr := d.header
	opts := d.opts
	d.mu.Unlock()
	if closed || hdr == nil {
		return image.Config{}
	}
	return configFromHeader(hdr, opts)
}

// HasJPEGReconstruct 返回当前容器是否携带可无损重建原始JPEG字节流的jbrd盒
// 返回: bool 是否支持无损JPEG重建
func (d *Decoder) HasJPEGReconstruct() bool {
	if d == nil {
		return false
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed || d.container == nil {
		return false
	}
	return len(d.container.jbrd) > 0
}

// Lossless 仅扫描帧头与必要全局树元信息判断该JXL流是否为严格像素无损Modular编码，不触发整图像素解码
// 入参: ctx 用于取消控制的Context
// 返回: bool 是否为像素无损流, error 解码器已关闭、取消、超限或解析错误
func (d *Decoder) Lossless(ctx context.Context) (bool, error) {
	if d == nil {
		return false, ErrClosed
	}
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return false, err
	}
	d.mu.Lock()
	if d.closed {
		d.mu.Unlock()
		return false, ErrClosed
	}
	pc := d.container
	hdr := d.header
	opts := d.opts
	start := d.framesStart
	d.mu.Unlock()
	if hdr.xybEncoded {
		return false, nil
	}
	lvl := pc.level
	if lvl == 0 {
		lvl = 5
	}
	pos := int64(start)
	if hdr.havePreview {
		nextOff, truncated, err := skipPreviewFrameFromSource(ctx, pc.source, pos, hdr, lvl, opts)
		if err != nil {
			return false, err
		}
		if truncated {
			return false, nil
		}
		pos = nextOff
	}
	var invisPixels uint64
	seenFrame := false
	for {
		if err := ctx.Err(); err != nil {
			return false, err
		}
		fh, toc, _, nlfg, numSections, payloadOff, err := readFrameHeaderAndTOCFromSource(ctx, pc.source, pos, hdr, false, lvl, opts, &invisPixels, 0)
		if err != nil {
			return false, err
		}
		seenFrame = true
		if fh.encoding != EncodingModular || fh.doYCbCr || fh.upsampling > 1 || fh.flags&(FlagNoise|FlagSplines) != 0 || fh.restoration.Gaborish || fh.restoration.EPFIters > 0 {
			return false, nil
		}
		for _, u := range fh.ecUpsampling {
			if u > 1 {
				return false, nil
			}
		}
		if numSections > 0 && len(toc.sizes) > 0 && toc.sizes[0] > 0 {
			isLosslessFrame, cerr := checkModularFrameLossless(ctx, pc.source, payloadOff, toc, numSections, nlfg, fh, hdr, opts, lvl)
			if cerr != nil {
				return false, cerr
			}
			if !isLosslessFrame {
				return false, nil
			}
		}
		pos = payloadOff + int64(toc.totalLen)
		if fh.isLast {
			break
		}
	}
	return seenFrame, nil
}

// Reduction 根据期望目标像素尺寸计算不小于该目标的最大可用2的幂降采样倍率（1直至4096），计入Crop裁剪区域且不触发像素解码
// 入参: target 期望显示目标宽高（宽与高均须大于0）
// 返回: int 推荐的降采样倍率, error 解码器已关闭、裁剪非法或目标尺寸非法时返回错误
func (d *Decoder) Reduction(target image.Point) (int, error) {
	if d == nil {
		return 0, ErrClosed
	}
	d.mu.Lock()
	if d.closed || d.header == nil {
		d.mu.Unlock()
		return 0, ErrClosed
	}
	w, h := d.info.Width, d.info.Height
	hdr := d.header
	opts := d.opts
	d.mu.Unlock()
	if target.X <= 0 || target.Y <= 0 {
		return 0, formatErr("decoder", "invalid target size")
	}
	if !opts.Crop.Empty() {
		outROI, _, err := resolveDecodeCrop(opts.Crop, hdr, opts)
		if err != nil {
			return 0, err
		}
		if outROI != nil {
			w, h = outROI.Dx(), outROI.Dy()
		}
	}
	if w <= 0 || h <= 0 {
		return 1, nil
	}
	best := 1
	for ds := 2; ds <= 4096; ds <<= 1 {
		rw := (w + ds - 1) / ds
		rh := (h + ds - 1) / ds
		if rw >= target.X && rh >= target.Y {
			best = ds
		} else {
			break
		}
	}
	return best, nil
}

// Decode 解码主图像（首帧或合成静态图）并返回高精度原生Raster
// 入参: ctx 用于取消控制的Context
// 返回: *Raster 主图像光栅数据, error 解码器已关闭、取消、超限或解码错误
func (d *Decoder) Decode(ctx context.Context) (*Raster, error) {
	ctx = normalizeContext(ctx)
	if d == nil {
		return nil, ErrClosed
	}
	d.mu.Lock()
	if d.closed {
		d.mu.Unlock()
		return nil, ErrClosed
	}
	pc := d.container
	hdr := d.header
	opts := d.opts
	start := d.framesStart
	d.mu.Unlock()
	outROI, rawROI, err := resolveDecodeCrop(opts.Crop, hdr, opts)
	if err != nil {
		return nil, err
	}
	if rawROI != nil && pc.source != nil && pc.codestream == nil {
		if r, ok, err := decodeSingleFrameRegionSparse(ctx, pc, hdr, int64(start), opts, rawROI, outROI); err != nil {
			return nil, err
		} else if ok {
			return r, nil
		}
	}
	cs, err := ensureCodestream(ctx, pc, opts.Limits)
	if err != nil {
		return nil, err
	}
	var first *Raster
	err = decodeCodestreamFramesStream(ctx, cs[start:], hdr, pc.level, opts, false, false, false, 0, rawROI, outROI, func(f Frame) error {
		first = f.Raster
		return errStopFrames
	})
	if err != nil && err != errStopFrames {
		return nil, err
	}
	if first == nil {
		return nil, formatErr("decoder", "codestream produced no visible frames")
	}
	return first, nil
}

// DecodeReduced 按2的幂降采样倍率执行低内存真降采样解码并输出缩小后的高精度Raster，优先跳过高频Pass与未命中分组I/O
// 入参: ctx 用于取消控制的Context, downsampling 降采样倍率（0或1表示全分辨率，支持2、4、8直至4096的2的幂）
// 返回: *Raster 降采样后的高精度光栅数据, error 倍率非法、解码器已关闭、取消、超限或解码错误
func (d *Decoder) DecodeReduced(ctx context.Context, downsampling int) (*Raster, error) {
	if d == nil {
		return nil, ErrClosed
	}
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if downsampling < 0 {
		return nil, formatErr("decoder", "downsampling must be a power of two between 1 and 4096")
	}
	if downsampling <= 1 {
		return d.Decode(ctx)
	}
	if downsampling > 4096 || downsampling&(downsampling-1) != 0 {
		return nil, formatErr("decoder", "downsampling must be a power of two between 1 and 4096")
	}
	d.mu.Lock()
	if d.closed {
		d.mu.Unlock()
		return nil, ErrClosed
	}
	pc := d.container
	hdr := d.header
	opts := d.opts
	start := d.framesStart
	d.mu.Unlock()
	if !opts.Crop.Empty() {
		full, err := d.Decode(ctx)
		if err != nil {
			return nil, err
		}
		return downsampleRaster(full, downsampling, opts.Limits)
	}
	r, handled, err := decodeReducedFast(ctx, pc, hdr, int64(start), opts, downsampling)
	if err != nil {
		return nil, err
	}
	if handled {
		return r, nil
	}
	full, err := d.Decode(ctx)
	if err != nil {
		return nil, err
	}
	return downsampleRaster(full, downsampling, opts.Limits)
}

// DecodeSize 根据期望显示目标尺寸自动选择最佳降采样倍率并执行低内存真降采样解码
// 入参: ctx 用于取消控制的Context, target 期望最小显示目标宽高
// 返回: *Raster 降采样后的高精度光栅数据, error 目标尺寸非法、解码器已关闭、取消或解码错误
func (d *Decoder) DecodeSize(ctx context.Context, target image.Point) (*Raster, error) {
	ds, err := d.Reduction(target)
	if err != nil {
		return nil, err
	}
	return d.DecodeReduced(ctx, ds)
}

// Frames 仅按需扫描所有帧头并返回帧元信息列表，不解码像素数据且在ReaderAt模式下跳过帧载荷读取
// 入参: ctx 用于取消控制的Context
// 返回: []FrameInfo 帧元信息列表, error 解码器已关闭、取消、超限或解析错误
func (d *Decoder) Frames(ctx context.Context) ([]FrameInfo, error) {
	if d == nil {
		return nil, ErrClosed
	}
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	d.mu.Lock()
	if d.closed {
		d.mu.Unlock()
		return nil, ErrClosed
	}
	pc := d.container
	hdr := d.header
	opts := d.opts
	start := d.framesStart
	d.mu.Unlock()
	lvl := pc.level
	if lvl == 0 {
		lvl = 5
	}
	pos := int64(start)
	if hdr.havePreview {
		nextOff, truncated, err := skipPreviewFrameFromSource(ctx, pc.source, pos, hdr, lvl, opts)
		if err != nil {
			return nil, err
		}
		if truncated {
			return nil, nil
		}
		pos = nextOff
	}
	var invisPixels uint64
	var out []FrameInfo
	totalLen := pc.source.length()
	for {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		fh, toc, _, _, _, payloadOff, err := readFrameHeaderAndTOCFromSource(ctx, pc.source, pos, hdr, false, lvl, opts, &invisPixels, 0)
		if err != nil {
			if opts.AllowPartialFiles && len(out) > 0 && canStopPartialOnErr(ctx, err) {
				break
			}
			return nil, err
		}
		avail := totalLen - payloadOff
		if opts.AllowPartialFiles && (avail < 0 || uint64(avail) < toc.totalLen) {
			out = append(out, fh.toInfo())
			break
		}
		if avail < 0 || uint64(avail) < toc.totalLen {
			return nil, formatErr("frame", "frame TOC total length exceeds remaining data")
		}
		out = append(out, fh.toInfo())
		pos = payloadOff + int64(toc.totalLen)
		if fh.isLast {
			break
		}
	}
	return out, nil
}

// DecodeFrames 按顺序流式解码所有可见帧并逐帧回调fn，fn返回非空错误时提前终止
// 入参: ctx 用于取消控制的Context, fn 每帧解码完成后的回调函数
// 返回: error 解码错误或回调函数返回的错误
func (d *Decoder) DecodeFrames(ctx context.Context, fn func(Frame) error) error {
	ctx = normalizeContext(ctx)
	if d == nil {
		return ErrClosed
	}
	if fn == nil {
		return formatErr("decoder", "nil frame callback")
	}
	d.mu.Lock()
	if d.closed {
		d.mu.Unlock()
		return ErrClosed
	}
	pc := d.container
	hdr := d.header
	opts := d.opts
	start := d.framesStart
	d.mu.Unlock()
	outROI, rawROI, err := resolveDecodeCrop(opts.Crop, hdr, opts)
	if err != nil {
		return err
	}
	cs, err := ensureCodestream(ctx, pc, opts.Limits)
	if err != nil {
		return err
	}
	return decodeCodestreamFramesStream(ctx, cs[start:], hdr, pc.level, opts, true, false, false, 0, rawROI, outROI, fn)
}

// DecodeAll 解码所有可见帧并返回完整动画序列
// 入参: ctx 用于取消控制的Context
// 返回: *Animation 包含元信息与所有可见帧的动画对象, error 解码器已关闭或解码错误
func (d *Decoder) DecodeAll(ctx context.Context) (*Animation, error) {
	ctx = normalizeContext(ctx)
	if d == nil {
		return nil, ErrClosed
	}
	d.mu.Lock()
	if d.closed {
		d.mu.Unlock()
		return nil, ErrClosed
	}
	pc := d.container
	hdr := d.header
	opts := d.opts
	info := cloneInfo(d.info)
	start := d.framesStart
	d.mu.Unlock()
	outROI, rawROI, err := resolveDecodeCrop(opts.Crop, hdr, opts)
	if err != nil {
		return nil, err
	}
	cs, err := ensureCodestream(ctx, pc, opts.Limits)
	if err != nil {
		return nil, err
	}
	var frames []Frame
	var totalMem uint64
	err = decodeCodestreamFramesStream(ctx, cs[start:], hdr, pc.level, opts, true, false, false, 0, rawROI, outROI, func(f Frame) error {
		if f.Raster != nil {
			hi1, pix := bits.Mul64(uint64(f.Raster.Width), uint64(f.Raster.Height))
			hi2, chBytes := bits.Mul64(uint64(len(f.Raster.Planes)+len(f.Raster.IntPlanes)), 4)
			hi3, frameBytes := bits.Mul64(pix, chBytes)
			var imgBytes uint64
			switch im := f.Image.(type) {
			case *image.Gray:
				imgBytes = uint64(len(im.Pix))
			case *image.Gray16:
				imgBytes = uint64(len(im.Pix))
			case *image.RGBA:
				imgBytes = uint64(len(im.Pix))
			case *image.NRGBA:
				imgBytes = uint64(len(im.Pix))
			case *image.RGBA64:
				imgBytes = uint64(len(im.Pix))
			case *image.NRGBA64:
				imgBytes = uint64(len(im.Pix))
			case *image.CMYK:
				imgBytes = uint64(len(im.Pix))
			}
			s1, c1 := bits.Add64(frameBytes, imgBytes, 0)
			nextMem, carry := bits.Add64(totalMem, s1, 0)
			if hi1 != 0 || hi2 != 0 || hi3 != 0 || c1 != 0 || carry != 0 {
				nextMem = math.MaxUint64
			}
			totalMem = nextMem
			if err := checkLimitsMemory(opts.Limits, totalMem, "animation frames buffer"); err != nil {
				return err
			}
		}
		frames = append(frames, f)
		return nil
	})
	if err != nil {
		return nil, err
	}
	return &Animation{Info: info, Frames: frames}, nil
}

// DecodeInto 解码主图像并按目标像素格式与步长直接打包写入交错像素缓冲dst
// 入参: ctx 用于取消控制的Context, dst 目标交错像素缓冲（Data为空时自动分配）
// 返回: error 解码或缓冲参数错误
func (d *Decoder) DecodeInto(ctx context.Context, dst *PixelBuffer) error {
	if d == nil {
		return ErrClosed
	}
	if dst == nil {
		return formatErr("decoder", "nil pixel buffer")
	}
	r, err := d.Decode(ctx)
	if err != nil {
		return err
	}
	return r.PackTo(dst)
}

// DecodeImage 解码主图像并转换为标准库image.Image，默认保留原色域不隐式执行ICC与色调映射，需sRGB显示请设置OutputColorEncoding或使用Raster.Display
// 入参: ctx 用于取消控制的Context
// 返回: image.Image 标准库图像对象, error 解码错误
func (d *Decoder) DecodeImage(ctx context.Context) (image.Image, error) {
	ctx = normalizeContext(ctx)
	if d == nil {
		return nil, ErrClosed
	}
	d.mu.Lock()
	if d.closed || d.header == nil {
		d.mu.Unlock()
		return nil, ErrClosed
	}
	pc := d.container
	hdr := d.header
	opts := d.opts
	start := d.framesStart
	d.mu.Unlock()
	if !opts.Crop.Empty() {
		r, err := d.Decode(ctx)
		if err != nil {
			return nil, err
		}
		return rasterToImage(r, hdr, opts, true), nil
	}
	cs, err := ensureCodestream(ctx, pc, opts.Limits)
	if err != nil {
		return nil, err
	}
	return decodeFirstFrameImage(ctx, cs[start:], hdr, pc.level, opts)
}

// DecodeFrame 按可见帧序号解码指定单帧，若容器含jxli帧索引盒则从最近关键帧偏移快速跳转
// 入参: ctx 用于取消控制的Context, frameIdx 0起始的目标可见帧索引
// 返回: *Frame 解码得到的目标帧, error 索引越界、解码器已关闭或解码错误
func (d *Decoder) DecodeFrame(ctx context.Context, frameIdx int) (*Frame, error) {
	ctx = normalizeContext(ctx)
	if d == nil {
		return nil, ErrClosed
	}
	if frameIdx < 0 {
		return nil, formatErr("decoder", "negative frame index")
	}
	d.mu.Lock()
	if d.closed {
		d.mu.Unlock()
		return nil, ErrClosed
	}
	pc := d.container
	hdr := d.header
	opts := d.opts
	start := d.framesStart
	d.mu.Unlock()
	outROI, rawROI, err := resolveDecodeCrop(opts.Crop, hdr, opts)
	if err != nil {
		return nil, err
	}
	streamStart := start
	skipPreview := false
	curIdx := 0
	usedIndex := false
	if !opts.Uncoalesced {
		if bestOff, bestFrame, _, ok := findBestFrameIndexEntry(pc, start, hdr, frameIdx); ok && bestFrame > 0 && bestOff > start {
			streamStart = bestOff
			skipPreview = true
			curIdx = bestFrame
			usedIndex = true
		}
	}
	decodeTarget := func(from int, pastPrev, reqKey bool, startIdx int) (*Frame, error) {
		var sliceData []byte
		if pc.codestream != nil {
			sliceData = pc.codestream[from:]
		} else {
			var merr error
			sliceData, merr = pc.source.materialize(ctx, int64(from), opts.Limits)
			if merr != nil {
				return nil, merr
			}
		}
		idx := startIdx
		var target *Frame
		err := decodeCodestreamFramesStream(ctx, sliceData, hdr, pc.level, opts, true, pastPrev, reqKey, uint64(startIdx), rawROI, outROI, func(f Frame) error {
			if idx == frameIdx {
				cp := f
				target = &cp
				return errStopFrames
			}
			idx++
			return nil
		})
		if err != nil && err != errStopFrames {
			return nil, err
		}
		return target, nil
	}
	target, err := decodeTarget(streamStart, skipPreview, usedIndex, curIdx)
	if (err != nil || target == nil) && usedIndex && ctx.Err() == nil {
		target, err = decodeTarget(start, false, false, 0)
	}
	if err != nil {
		return nil, err
	}
	if target == nil {
		return nil, formatErrf("decoder", "frame index %d out of range", frameIdx)
	}
	return target, nil
}

// DecodeFrameAtTime 按动画时间戳解码对应的可见帧，容器含jxli索引时优先从最近关键帧快速跳转
// 入参: ctx 用于取消控制的Context, target 目标播放时间戳（相对于动画起点，非负）
// 返回: *Frame 覆盖目标时间戳的可见帧, error 时间戳为负、超出总时长、解码器已关闭或解码错误
func (d *Decoder) DecodeFrameAtTime(ctx context.Context, target time.Duration) (*Frame, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if d == nil {
		return nil, ErrClosed
	}
	if target < 0 {
		return nil, formatErr("decoder", "negative timestamp")
	}
	it, err := d.NewFrameIterator(ctx)
	if err != nil {
		return nil, err
	}
	defer it.Close()
	if err := it.SeekTime(ctx, target); err != nil {
		return nil, err
	}
	fr, err := it.Next(ctx)
	if err != nil {
		if errors.Is(err, io.EOF) {
			return nil, formatErr("decoder", "timestamp out of range")
		}
		return nil, err
	}
	return fr, nil
}

// NewFrameIterator 创建持有会话状态的顺序逐帧解码迭代器
// 入参: ctx 用于取消控制的Context
// 返回: *FrameIterator 顺序逐帧迭代器, error 解码器已关闭、取消、超限或预览头跳过错误
func (d *Decoder) NewFrameIterator(ctx context.Context) (*FrameIterator, error) {
	if d == nil {
		return nil, ErrClosed
	}
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	d.mu.Lock()
	if d.closed {
		d.mu.Unlock()
		return nil, ErrClosed
	}
	pc := d.container
	hdr := d.header
	opts := d.opts
	start := d.framesStart
	d.mu.Unlock()
	outROI, rawROI, err := resolveDecodeCrop(opts.Crop, hdr, opts)
	if err != nil {
		return nil, err
	}
	cs, err := ensureCodestream(ctx, pc, opts.Limits)
	if err != nil {
		return nil, err
	}
	pcCopy := *pc
	pcCopy.codestream = cs
	it := &FrameIterator{
		pc:          &pcCopy,
		framesStart: start,
		hdr:         hdr,
		opts:        opts,
		outROI:      outROI,
		rawROI:      rawROI,
	}
	if err := it.Reset(); err != nil {
		return nil, err
	}
	return it, nil
}

// Index 返回迭代器下次Next将读取的0起始可见帧序号
// 返回: int 当前可见帧序号（接收者为nil时返回0）
func (it *FrameIterator) Index() int {
	if it == nil {
		return 0
	}
	return it.curFrameIdx
}

// Timestamp 返回迭代器当前已累计的动画播放时间戳
// 返回: time.Duration 累计播放时间戳（非动画或接收者为nil时返回0）
func (it *FrameIterator) Timestamp() time.Duration {
	if it == nil || it.hdr == nil || !it.hdr.haveAnimation || it.hdr.animation.TPSNumerator == 0 {
		return 0
	}
	den := uint64(it.hdr.animation.TPSDenominator)
	if den == 0 {
		den = 1
	}
	num := uint64(it.hdr.animation.TPSNumerator)
	hi, lo := bits.Mul64(it.curTicks, den)
	hiNs, loNs := bits.Mul64(lo, uint64(time.Second))
	hiTotal := hi*uint64(time.Second) + hiNs
	if hiTotal >= num {
		return time.Duration(math.MaxInt64)
	}
	q, _ := bits.Div64(hiTotal, loNs, num)
	if q > uint64(math.MaxInt64) {
		return time.Duration(math.MaxInt64)
	}
	return time.Duration(q)
}

// Close 关闭帧迭代器并释放内部参考帧与位流引用，实现io.Closer接口
// 返回: error 始终返回nil
func (it *FrameIterator) Close() error {
	if it == nil {
		return nil
	}
	it.pc = nil
	it.br = nil
	it.hdr = nil
	it.st = decodeSessionState{}
	it.done = true
	return nil
}

// Reset 将帧迭代器重置回首帧起点并清空全部参考帧与LF帧会话状态
// 返回: error 迭代器未初始化或预览帧头跳过错误
func (it *FrameIterator) Reset() error {
	if it == nil || it.pc == nil || it.hdr == nil {
		return ErrClosed
	}
	lvl := it.pc.level
	if lvl == 0 {
		lvl = 5
	}
	br := newBitReader(it.pc.codestream[it.framesStart:])
	done := false
	var initInvis uint64
	if it.hdr.havePreview {
		truncated, err := skipPreviewFrame(br, it.hdr, lvl, it.opts)
		if err != nil {
			return err
		}
		done = truncated
		initInvis = 1
	}
	it.br = br
	it.st = decodeSessionState{invisFrameIdx: initInvis, strictLevel: lvl}
	it.emitted = 0
	it.curFrameIdx = 0
	it.curTicks = 0
	it.lastVisZeroDur = false
	it.done = done
	return nil
}

// Next 顺序解码并返回下一个可见帧，所有帧解码完成时返回nil与io.EOF
// 入参: ctx 用于取消控制的Context
// 返回: *Frame 下一个可见帧（结束时为nil）, error 到达末尾时返回io.EOF或解码错误
func (it *FrameIterator) Next(ctx context.Context) (*Frame, error) {
	return it.nextFrame(ctx, true, false)
}

// Skip 跳过下一个可见帧并保持参考帧与混合会话状态同步，到达末尾时返回io.EOF
// 入参: ctx 用于取消控制的Context
// 返回: error 到达末尾时返回io.EOF或解码错误
func (it *FrameIterator) Skip(ctx context.Context) error {
	_, err := it.nextFrame(ctx, false, false)
	return err
}

// Seek 将迭代器定位至指定可见帧序号（0起始），下次调用Next将返回该帧；容器含jxli索引时优先从最近关键帧跳转，失败不破坏当前状态
// 入参: ctx 用于取消控制的Context, frameIdx 0起始的目标可见帧索引
// 返回: error 迭代器未初始化、索引越界或解码错误
func (it *FrameIterator) Seek(ctx context.Context, frameIdx int) error {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return err
	}
	if frameIdx < 0 {
		return formatErr("decoder", "negative frame index")
	}
	if it == nil || it.pc == nil || it.hdr == nil {
		return ErrClosed
	}
	if frameIdx == it.curFrameIdx && !it.done {
		return nil
	}
	tmp := *it
	if it.br != nil {
		brCopy := *it.br
		tmp.br = &brCopy
	}
	usedIndex := false
	if !tmp.opts.Uncoalesced {
		if bestOff, bestFrame, bestTicks, ok := findBestFrameIndexEntry(tmp.pc, tmp.framesStart, tmp.hdr, frameIdx); ok && bestFrame > 0 && bestOff > tmp.framesStart {
			if frameIdx < tmp.curFrameIdx || bestFrame > tmp.curFrameIdx || tmp.done {
				lvl := tmp.pc.level
				if lvl == 0 {
					lvl = 5
				}
				tmp.br = newBitReader(tmp.pc.codestream[bestOff:])
				tmp.st = decodeSessionState{visFrameIdx: uint64(bestFrame), fromIndexSeek: true, strictLevel: lvl}
				tmp.emitted = bestFrame
				tmp.curFrameIdx = bestFrame
				tmp.curTicks = bestTicks
				tmp.done = false
				usedIndex = true
			}
		}
	}
	if !usedIndex && (frameIdx < tmp.curFrameIdx || tmp.done) {
		if err := tmp.Reset(); err != nil {
			return err
		}
	}
	advance := func(reqFirstKey bool) error {
		first := true
		for tmp.curFrameIdx < frameIdx {
			if _, err := tmp.nextFrame(ctx, false, reqFirstKey && first); err != nil {
				return err
			}
			first = false
		}
		if tmp.done {
			return io.EOF
		}
		if reqFirstKey && first {
			peekBR := newBitReader(tmp.br.data[tmp.br.byteOffset():])
			fh, err := readFrameHeader(peekBR, tmp.hdr, false)
			if err != nil {
				return err
			}
			if !isIndependentKeyframe(fh) {
				return formatErr("decoder", "indexed frame is not an independent keyframe")
			}
		}
		return nil
	}
	err := advance(usedIndex)
	if err != nil && usedIndex && ctx.Err() == nil {
		if rerr := tmp.Reset(); rerr != nil {
			return rerr
		}
		err = advance(false)
	}
	if err != nil {
		if errors.Is(err, io.EOF) {
			return formatErrf("decoder", "frame index %d out of range", frameIdx)
		}
		return err
	}
	*it = tmp
	return nil
}

// SeekTime 将迭代器定位至覆盖目标动画时间戳的可见帧，下次调用Next将返回该帧；容器含jxli索引时优先从最近关键帧跳转，失败不破坏当前状态
// 入参: ctx 用于取消控制的Context, target 目标播放时间戳（非负）
// 返回: error 迭代器未初始化、时间戳为负、超出总时长或解码错误
func (it *FrameIterator) SeekTime(ctx context.Context, target time.Duration) error {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return err
	}
	if target < 0 {
		return formatErr("decoder", "negative timestamp")
	}
	if it == nil || it.pc == nil || it.hdr == nil {
		return ErrClosed
	}
	if !it.hdr.haveAnimation {
		if target > 0 {
			return formatErr("decoder", "timestamp out of range")
		}
		if it.curFrameIdx == 0 && !it.done {
			return nil
		}
		return it.Reset()
	}
	targetTicks := durationToAnimTicks(target, it.hdr.animation)
	tmp := *it
	if it.br != nil {
		brCopy := *it.br
		tmp.br = &brCopy
	}
	usedIndex := false
	if !tmp.opts.Uncoalesced {
		if bestOff, bestFrame, bestTicks, ok := findBestFrameIndexEntryByTime(tmp.pc, tmp.framesStart, tmp.hdr, targetTicks); ok && bestFrame > 0 && bestOff > tmp.framesStart {
			if targetTicks < tmp.curTicks || bestTicks > tmp.curTicks || tmp.done {
				lvl := tmp.pc.level
				if lvl == 0 {
					lvl = 5
				}
				tmp.br = newBitReader(tmp.pc.codestream[bestOff:])
				tmp.st = decodeSessionState{visFrameIdx: uint64(bestFrame), fromIndexSeek: true, strictLevel: lvl}
				tmp.emitted = bestFrame
				tmp.curFrameIdx = bestFrame
				tmp.curTicks = bestTicks
				tmp.lastVisZeroDur = false
				tmp.done = false
				usedIndex = true
			}
		}
	}
	if !usedIndex && (targetTicks < tmp.curTicks || (targetTicks == tmp.curTicks && tmp.lastVisZeroDur) || tmp.done) {
		if err := tmp.Reset(); err != nil {
			return err
		}
	}
	advanceToTime := func(reqFirstKey bool) error {
		first := true
		for {
			if err := ctx.Err(); err != nil {
				return err
			}
			if tmp.done {
				return io.EOF
			}
			savedBR := *tmp.br
			fh, err := readFrameHeader(tmp.br, tmp.hdr, false)
			if err != nil {
				return err
			}
			if first && reqFirstKey && !isIndependentKeyframe(fh) {
				return formatErr("decoder", "indexed frame is not an independent keyframe")
			}
			*tmp.br = savedBR
			isVis := fh.normalFrame && (tmp.opts.Uncoalesced || fh.duration > 0 || fh.isLast)
			if isVis {
				endTicks, carry := bits.Add64(tmp.curTicks, uint64(fh.duration), 0)
				if carry != 0 {
					endTicks = math.MaxUint64
				}
				if endTicks > targetTicks || (fh.duration == 0 && tmp.curTicks == targetTicks) {
					return nil
				}
			}
			if _, _, err := tmp.stepOneRawFrame(ctx, false, reqFirstKey && first); err != nil {
				return err
			}
			first = false
		}
	}
	err := advanceToTime(usedIndex)
	if err != nil && usedIndex && ctx.Err() == nil {
		if rerr := tmp.Reset(); rerr != nil {
			return rerr
		}
		err = advanceToTime(false)
	}
	if err != nil {
		if errors.Is(err, io.EOF) {
			return formatErr("decoder", "timestamp out of range")
		}
		return err
	}
	*it = tmp
	return nil
}

// DecodeRegion 解码主图像中指定矩形区域（ROI）并返回裁剪后的高精度Raster，多组单帧图像仅按需读取并解码覆盖目标区域的分组
// 入参: ctx 用于取消控制的Context, rect 目标输出坐标系中的裁剪矩形
// 返回: *Raster 裁剪后的区域光栅数据, error 区域无效、解码器已关闭或解码错误
func (d *Decoder) DecodeRegion(ctx context.Context, rect image.Rectangle) (*Raster, error) {
	ctx = normalizeContext(ctx)
	if d == nil {
		return nil, ErrClosed
	}
	d.mu.Lock()
	if d.closed {
		d.mu.Unlock()
		return nil, ErrClosed
	}
	pc := d.container
	hdr := d.header
	opts := d.opts
	start := d.framesStart
	d.mu.Unlock()
	if rect.Empty() {
		return nil, formatErr("decoder", "region outside image bounds")
	}
	outROI, rawROI, err := resolveDecodeCrop(rect, hdr, opts)
	if err != nil {
		return nil, err
	}
	if rawROI != nil && pc.source != nil && pc.codestream == nil {
		if r, ok, err := decodeSingleFrameRegionSparse(ctx, pc, hdr, int64(start), opts, rawROI, outROI); err != nil {
			return nil, err
		} else if ok {
			return r, nil
		}
	}
	cs, err := ensureCodestream(ctx, pc, opts.Limits)
	if err != nil {
		return nil, err
	}
	var first *Raster
	err = decodeCodestreamFramesStream(ctx, cs[start:], hdr, pc.level, opts, false, false, false, 0, rawROI, outROI, func(f Frame) error {
		first = f.Raster
		return errStopFrames
	})
	if err != nil && err != errStopFrames {
		return nil, err
	}
	if first == nil {
		return nil, formatErr("decoder", "codestream produced no visible frames")
	}
	return first, nil
}

// DecodePreview 解码内嵌预览帧，无预览帧或设置了SkipPreview时返回nil
// 入参: ctx 用于取消控制的Context
// 返回: *Raster 预览帧光栅数据, error 解码器已关闭或解码错误
func (d *Decoder) DecodePreview(ctx context.Context) (*Raster, error) {
	if d == nil {
		return nil, ErrClosed
	}
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	d.mu.Lock()
	if d.closed {
		d.mu.Unlock()
		return nil, ErrClosed
	}
	pc := d.container
	hdr := d.header
	opts := d.opts
	start := d.framesStart
	d.mu.Unlock()
	if !hdr.havePreview || opts.SkipPreview {
		return nil, nil
	}
	lvl := pc.level
	if lvl == 0 {
		lvl = 5
	}
	var prevInvis uint64
	pfh, ptoc, numGroups, numLFGroups, numSections, payloadOff, err := readFrameHeaderAndTOCFromSource(ctx, pc.source, int64(start), hdr, true, lvl, opts, &prevInvis, 0)
	if err != nil {
		return nil, err
	}
	prevHdr := *hdr
	prevHdr.width = hdr.preview.Width
	prevHdr.height = hdr.preview.Height
	avail := pc.source.length() - payloadOff
	readLen := int64(ptoc.totalLen)
	if opts.AllowPartialFiles && uint64(max(int64(0), avail)) < ptoc.totalLen {
		readLen = max(int64(0), avail)
	}
	payload, err := pc.source.readRange(ctx, payloadOff, readLen, opts.Limits)
	if err != nil {
		return nil, err
	}
	pfh.isLast = true
	pfh.normalFrame = true
	st := decodeSessionState{invisFrameIdx: 1, strictLevel: lvl}
	return decodeSingleFrame(ctx, payload, pfh, ptoc, numGroups, numLFGroups, numSections, &prevHdr, &st, opts, nil, nil)
}

// DecodePreviewInto 解码内嵌预览帧并按目标像素格式直接打包写入交错像素缓冲dst
// 入参: ctx 用于取消控制的Context, dst 目标交错像素缓冲（Data为空时自动分配）
// 返回: error 无预览帧、解码或缓冲参数错误
func (d *Decoder) DecodePreviewInto(ctx context.Context, dst *PixelBuffer) error {
	if d == nil {
		return ErrClosed
	}
	if dst == nil {
		return formatErr("decoder", "nil pixel buffer")
	}
	r, err := d.DecodePreview(ctx)
	if err != nil {
		return err
	}
	if r == nil {
		return formatErr("decoder", "no preview frame available")
	}
	return r.PackTo(dst)
}

// DecodeGainMap 解码ISO/IEC 18181-2 jhgm盒中内嵌的HDR增益图图像，无增益图时返回nil
// 入参: ctx 用于取消控制的Context
// 返回: *Raster 增益图光栅数据, error 解码器已关闭、嵌套非法或解码错误
func (d *Decoder) DecodeGainMap(ctx context.Context) (*Raster, error) {
	if d == nil {
		return nil, ErrClosed
	}
	r, _, err := d.decodeGainMapInternal(ctx)
	return r, err
}

// DecodeHDR 解码主图像并在存在ISO/IEC 18181-2 jhgm增益图盒时自动对齐方向与替代色彩空间合成目标Headroom的HDR线性光栅
// 入参: ctx 用于取消控制的Context, displayHeadroom 目标显示对数动态范围余量（0表示SDR，正数表示HDR增益档位）
// 返回: *Raster 合成后的高精度光栅图像（无增益图时直接返回主图像光栅）, error 解码或增益图合成错误
func (d *Decoder) DecodeHDR(ctx context.Context, displayHeadroom float64) (*Raster, error) {
	if d == nil {
		return nil, ErrClosed
	}
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	d.mu.Lock()
	if d.closed {
		d.mu.Unlock()
		return nil, ErrClosed
	}
	pc := d.container
	hdr := d.header
	opts := d.opts
	start := d.framesStart
	d.mu.Unlock()
	gm := pc.gainMap
	if gm == nil || len(gm.Codestream) == 0 || len(gm.Metadata) == 0 {
		return d.Decode(ctx)
	}
	meta, err := ParseGainMapMetadata(gm.Metadata)
	if err != nil {
		return nil, err
	}
	outROI, rawROI, err := resolveDecodeCrop(opts.Crop, hdr, opts)
	if err != nil {
		return nil, err
	}
	origPremul := false
	for _, ec := range hdr.extraChannels {
		if ec.Type == ExtraChannelAlpha {
			origPremul = ec.AlphaAssociated
			break
		}
	}
	baseOpts := opts
	baseOpts.OutputColorEncoding = nil
	baseOpts.OutputICCProfile = nil
	baseOpts.DisplayNits = 0
	baseOpts.CMS = nil
	baseOpts.UnpremultiplyAlpha = true
	cs, err := ensureCodestream(ctx, pc, opts.Limits)
	if err != nil {
		return nil, err
	}
	var base *Raster
	err = decodeCodestreamFramesStream(ctx, cs[start:], hdr, pc.level, baseOpts, false, false, false, 0, rawROI, outROI, func(f Frame) error {
		base = f.Raster
		return errStopFrames
	})
	if err != nil && err != errStopFrames {
		return nil, err
	}
	if base == nil {
		return nil, formatErr("decoder", "codestream produced no visible frames")
	}
	gmRaster, gmOri, err := d.decodeGainMapInternal(ctx)
	if err != nil {
		return nil, err
	}
	if !opts.KeepOrientation && !opts.Uncoalesced && hdr.orientation > OrientationIdentity && gmOri == OrientationIdentity {
		if err := gmRaster.ApplyOrientation(hdr.orientation); err != nil {
			return nil, err
		}
	}
	if outROI != nil && !outROI.Empty() {
		fullW, fullH := int(hdr.width), int(hdr.height)
		if !opts.KeepOrientation && !opts.Uncoalesced {
			fullW, fullH = hdr.orientedSize()
		}
		if outROI.Min.X != 0 || outROI.Min.Y != 0 || outROI.Dx() != fullW || outROI.Dy() != fullH {
			gmRaster = resampleGainMapToROI(gmRaster, fullW, fullH, *outROI)
		}
	}
	var altCE *ColorEncoding
	if gm.HasAltColor {
		ce := gm.AltColorEncoding
		altCE = &ce
	}
	out, err := ApplyGainMapWithOptions(ctx, base, gmRaster, meta, displayHeadroom, &GainMapApplyOptions{
		AltColorEncoding: altCE,
		AltICC:           gm.AltICC,
		CMS:              opts.CMS,
		Limits:           opts.Limits,
	})
	if err != nil {
		return nil, err
	}
	sdrWhite := 255.0
	if hdr.toneMapping.IntensityTarget > 0 {
		if meta.BaseHDRHeadroom == 0 {
			sdrWhite = float64(hdr.toneMapping.IntensityTarget)
			out.ToneMapping.IntensityTarget = hdr.toneMapping.IntensityTarget
		} else if meta.BaseHDRHeadroom > 0 {
			sdrWhite = float64(hdr.toneMapping.IntensityTarget) / math.Exp2(meta.BaseHDRHeadroom)
			out.ToneMapping.IntensityTarget = float32(sdrWhite)
		}
	}
	if opts.OutputColorEncoding != nil || len(opts.OutputICCProfile) > 0 || opts.DisplayNits > 0 || opts.CMS != nil {
		var effPeakNits float64
		effHeadroom := meta.BaseHDRHeadroom
		if meta.AltHDRHeadroom != meta.BaseHDRHeadroom {
			w := clamp01((displayHeadroom - meta.BaseHDRHeadroom) / (meta.AltHDRHeadroom - meta.BaseHDRHeadroom))
			effHeadroom = meta.BaseHDRHeadroom + w*(meta.AltHDRHeadroom-meta.BaseHDRHeadroom)
		}
		if effHeadroom > 0 {
			effPeakNits = sdrWhite * math.Exp2(effHeadroom)
		}
		needPeakNorm := effPeakNits > sdrWhite && (opts.DisplayNits > 0 ||
			(opts.OutputColorEncoding != nil && (opts.OutputColorEncoding.TransferFunction == TransferHLG || opts.OutputColorEncoding.TransferFunction == TransferPQ)))
		inPlanes := out.Planes
		inTM := out.ToneMapping
		if needPeakNorm {
			sc := float32(sdrWhite / effPeakNits)
			inPlanes = make([][]float32, len(out.Planes))
			for c := range out.ColorChannels {
				cp := make([]float32, len(out.Planes[c]))
				for i, v := range out.Planes[c] {
					cp[i] = v * sc
				}
				inPlanes[c] = cp
			}
			copy(inPlanes[out.ColorChannels:], out.Planes[out.ColorChannels:])
			inTM.IntensityTarget = float32(effPeakNits)
		}
		outHdr := &codestreamHeader{
			width:         uint32(out.Width),
			height:        uint32(out.Height),
			bitDepth:      out.BitDepth,
			colorEncoding: out.ColorEncoding,
			iccProfile:    out.ICCProfile,
			toneMapping:   inTM,
			extraChannels: out.ExtraChannels,
		}
		planes, outCE, outICC, outColorCh, cmsUsed, cerr := convertOutputColorSpaceWithLimits(ctx, inPlanes, false, outHdr, opts.OutputColorEncoding, opts.OutputICCProfile, opts.DisplayNits, opts.CMS, out.ColorChannels, opts.Limits)
		if cerr != nil {
			return nil, cerr
		}
		planes, outExtra := syncCMYKOutputPlanes(planes, out.ExtraChannels, outICC, outColorCh, out.BitDepth, cmsUsed)
		out.Planes = planes
		out.ColorEncoding = outCE
		out.ICCProfile = outICC
		out.ColorChannels = outColorCh
		out.ExtraChannels = outExtra
		out.IntPlanes = nil
		if needPeakNorm {
			if opts.DisplayNits > 0 && float32(opts.DisplayNits) < inTM.IntensityTarget {
				inTM.IntensityTarget = float32(opts.DisplayNits)
			}
			out.ToneMapping = inTM
		}
	}
	if origPremul && !opts.UnpremultiplyAlpha {
		aIdx := out.AlphaIndex()
		if aIdx >= 0 && out.ColorChannels+aIdx < len(out.Planes) && iccOutputColorSpace(out.ICCProfile) != "CMYK" {
			aPlane := out.Planes[out.ColorChannels+aIdx]
			for c := range out.ColorChannels {
				if len(out.Planes[c]) == len(aPlane) {
					for i, a := range aPlane {
						out.Planes[c][i] *= float32(clamp01(float64(a)))
					}
				}
			}
			out.ExtraChannels[aIdx].AlphaAssociated = true
		}
	}
	return out, nil
}

// decodeGainMapInternal 解码jhgm内嵌增益图光栅并一并返回其码流头原始方向标识以供DecodeHDR避免二次解析
// 入参: ctx 用于取消控制的Context
// 返回: *Raster 增益图光栅数据, Orientation 增益图码流原始方向, error 解码器已关闭或解码错误
func (d *Decoder) decodeGainMapInternal(ctx context.Context) (*Raster, Orientation, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, OrientationIdentity, err
	}
	d.mu.Lock()
	if d.closed {
		d.mu.Unlock()
		return nil, OrientationIdentity, ErrClosed
	}
	pc := d.container
	opts := d.opts
	d.mu.Unlock()
	if pc.gainMap == nil || len(pc.gainMap.Codestream) == 0 {
		return nil, OrientationIdentity, nil
	}
	fmtKind := detectFormat(pc.gainMap.Codestream)
	if fmtKind != FormatCodestream && fmtKind != FormatContainer {
		return nil, OrientationIdentity, formatErr("jhgm", "embedded gain map must be a JXL codestream or container")
	}
	gmOpts := opts
	gmOpts.Warning = nil
	gmOpts.Crop = image.Rectangle{}
	gmOpts.OutputColorEncoding = nil
	gmOpts.OutputICCProfile = nil
	gmOpts.DisplayNits = 0
	gmOpts.Downsampling = 0
	gmOpts.MaxPasses = 0
	gmOpts.RenderSpotColor = false
	gmOpts.KeepOrientation = opts.KeepOrientation || opts.Uncoalesced
	gmOpts.Uncoalesced = false
	gmOpts.UnpremultiplyAlpha = false
	gmOpts.CMS = nil
	gmDec, err := newDecoderFromBytes(ctx, pc.gainMap.Codestream, gmOpts)
	if err != nil {
		return nil, OrientationIdentity, err
	}
	defer gmDec.Close()
	if gmDec.container != nil && gmDec.container.gainMap != nil {
		return nil, OrientationIdentity, formatErr("jhgm", "nested jhgm box inside gain map")
	}
	gmOri := gmDec.header.orientation
	r, err := gmDec.Decode(ctx)
	return r, gmOri, err
}

// Write 记录传入的只读切片引用并返回写入长度
// 入参: p 输入字节切片
// 返回: int 切片长度, error 始终返回nil
func (c *bytesSliceCapture) Write(p []byte) (int, error) {
	c.data = p
	return len(p), nil
}

// stepOneRawFrame 从码流解码严格单个物理帧并同步参考帧会话状态，仅当该帧为可见输出帧时返回非nil帧对象
// 入参: ctx 用于取消控制的Context, needImage 是否同步构造image.Image, requireKeyframe 是否要求该物理帧为独立关键帧
// 返回: *Frame 若为可见帧则返回解码结果否则为nil, bool 是否为可见帧, error 到达末尾时返回io.EOF或解码错误
func (it *FrameIterator) stepOneRawFrame(ctx context.Context, needImage, requireKeyframe bool) (*Frame, bool, error) {
	if err := ctx.Err(); err != nil {
		return nil, false, err
	}
	if it.done {
		return nil, false, io.EOF
	}
	fh, err := readFrameHeader(it.br, it.hdr, false)
	if err != nil {
		it.done = true
		if it.opts.AllowPartialFiles && it.emitted > 0 && canStopPartialOnErr(ctx, err) {
			return nil, false, io.EOF
		}
		return nil, false, err
	}
	if requireKeyframe && !isIndependentKeyframe(fh) {
		it.done = true
		return nil, false, formatErr("decoder", "indexed frame is not an independent keyframe")
	}
	if it.opts.StrictLevel {
		if err := validateStrictFrameLevel(it.hdr, fh, it.st.strictLevel, &it.st.invisPixels); err != nil {
			it.done = true
			return nil, false, err
		}
	}
	numGroups, numLFGroups, numSections, err := checkFrameLimits(it.opts.Limits, it.hdr, fh)
	if err != nil {
		it.done = true
		return nil, false, err
	}
	toc, err := readFrameTOCExCtx(ctx, it.br, numSections, it.opts.AllowPartialFiles, it.opts.Limits)
	if err != nil {
		it.done = true
		if it.opts.AllowPartialFiles && it.emitted > 0 && canStopPartialOnErr(ctx, err) {
			return nil, false, io.EOF
		}
		return nil, false, err
	}
	avail := len(it.br.data) - it.br.byteOffset()
	var payload []byte
	if it.opts.AllowPartialFiles && uint64(avail) < toc.totalLen {
		if it.opts.Warning != nil {
			it.opts.Warning(Diagnostic{Offset: int64(it.br.byteOffset()), Message: "truncated frame payload, decoding available partial sections"})
		}
		payload, err = it.br.readBytesAligned(max(0, avail))
	} else {
		payload, err = it.br.readBytesAligned(int(toc.totalLen))
	}
	if err != nil {
		it.done = true
		return nil, false, err
	}
	partialAtEnd := it.opts.AllowPartialFiles && it.br.remainingBits() <= 0
	decodeFH := fh
	if partialAtEnd && fh.normalFrame && !fh.isLast && fh.duration == 0 && it.emitted == 0 {
		cp := *fh
		cp.isLast = true
		decodeFH = &cp
	}
	isNormVisible := decodeFH.normalFrame && (decodeFH.duration > 0 || decodeFH.isLast)
	if isNormVisible {
		it.st.visFrameIdx++
		it.st.invisFrameIdx = 0
	} else {
		it.st.invisFrameIdx++
	}
	frameROI := it.rawROI
	if !decodeFH.isLast || decodeFH.lfLevel > 0 {
		frameROI = nil
	}
	raster, err := decodeSingleFrame(ctx, payload, decodeFH, toc, numGroups, numLFGroups, numSections, it.hdr, &it.st, it.opts, frameROI, it.outROI)
	if err != nil {
		it.done = true
		if it.opts.AllowPartialFiles && it.emitted > 0 && canStopPartialOnErr(ctx, err) {
			return nil, false, io.EOF
		}
		return nil, false, err
	}
	if fh.isLast || partialAtEnd {
		it.done = true
	}
	shouldEmit := decodeFH.normalFrame && (it.opts.Uncoalesced || decodeFH.duration > 0 || decodeFH.isLast)
	if shouldEmit && raster != nil {
		it.emitted++
		it.curFrameIdx++
		it.lastVisZeroDur = fh.duration == 0
		nextTicks, carry := bits.Add64(it.curTicks, uint64(fh.duration), 0)
		if carry != 0 {
			nextTicks = math.MaxUint64
		}
		it.curTicks = nextTicks
		var img image.Image
		if needImage {
			img = rasterToImage(raster, it.hdr, it.opts, false)
		}
		return &Frame{
			Raster:          raster,
			Image:           img,
			Duration:        fh.duration,
			Timecode:        fh.timecode,
			Name:            fh.name,
			Blend:           fh.blendingInfo,
			ECBlend:         append([]BlendingInfo(nil), fh.ecBlendingInfo...),
			SaveAsReference: fh.saveAsReference,
			X0:              int(fh.x0),
			Y0:              int(fh.y0),
		}, true, nil
	}
	return nil, false, nil
}

// nextFrame 推进帧迭代器解码下一个可见帧，按needImage决定是否构造标准库image.Image
// 入参: ctx 用于取消控制的Context, needImage 是否同步构造image.Image, requireKeyframe 是否要求首帧为独立关键帧
// 返回: *Frame 下一个可见帧（结束时为nil）, error 到达末尾时返回io.EOF或解码错误
func (it *FrameIterator) nextFrame(ctx context.Context, needImage, requireKeyframe bool) (*Frame, error) {
	ctx = normalizeContext(ctx)
	if it == nil || it.br == nil || it.hdr == nil {
		return nil, ErrClosed
	}
	if it.done {
		return nil, io.EOF
	}
	firstStep := true
	for {
		fr, emitted, err := it.stepOneRawFrame(ctx, needImage, firstStep && requireKeyframe)
		if err != nil {
			return nil, err
		}
		firstStep = false
		if emitted {
			return fr, nil
		}
		if it.done {
			return nil, io.EOF
		}
	}
}
