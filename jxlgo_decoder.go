// Copyright 2026 肖其顿 (XIAO QI DUN)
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
	"image/color"
	"io"
	"sync"
)

// errStopFrames 表示在首帧解码完成后提前终止帧迭代的内部哨兵错误
var errStopFrames = formatErr("decoder", "stop frame iteration")

// Decoder 表示可复用的JXL图像与动画解码器
type Decoder struct {
	mu          sync.Mutex
	closed      bool
	opts        DecodeOptions
	container   *parsedContainer
	header      *codestreamHeader
	info        Info
	framesStart int
}

// decodeSessionState 维护多帧解码过程中的参考帧缓冲、LF帧缓冲及可见与不可见帧计数
type decodeSessionState struct {
	refs          [4]*refFrameBuffer
	lfFrames      [4]*refFrameBuffer
	visFrameIdx   uint64
	invisFrameIdx uint64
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
	var data []byte
	var err error
	if o.Limits.MaxInputBytes > 0 {
		lr := io.LimitReader(r, int64(o.Limits.MaxInputBytes)+1)
		data, err = io.ReadAll(lr)
		if err != nil {
			return nil, err
		}
		if uint64(len(data)) > o.Limits.MaxInputBytes {
			return nil, limitErr("input", o.Limits.MaxInputBytes, uint64(len(data)), "input stream exceeds limit")
		}
	} else {
		data, err = io.ReadAll(r)
		if err != nil {
			return nil, err
		}
	}
	return newDecoderFromBytes(ctx, data, o)
}

// NewDecoderAt 从io.ReaderAt与总字节长度初始化JXL解码器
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
	if err := checkLimitsInput(o.Limits, uint64(size)); err != nil {
		return nil, err
	}
	data := make([]byte, size)
	if _, err := r.ReadAt(data, 0); err != nil && err != io.EOF {
		return nil, err
	}
	return newDecoderFromBytes(ctx, data, o)
}

// newDecoderFromBytes 从完整字节切片解析JXL容器或裸码流并构造解码器实例
// 入参: ctx 用于取消控制的Context, data 完整输入字节数据, opts 解码选项
// 返回: *Decoder 解码器实例, error 容器或码流头解析错误
func newDecoderFromBytes(ctx context.Context, data []byte, opts DecodeOptions) (*Decoder, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	pc, err := parseContainerOrCodestream(data, opts.Limits)
	if err != nil {
		return nil, err
	}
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
	br := newBitReader(pc.codestream)
	hdr, err := readCodestreamHeader(br, opts.Limits)
	if err != nil {
		return nil, err
	}
	if err := br.zeroPadToByte(); err != nil {
		return nil, err
	}
	framesStart := br.byteOffset()
	dispW, dispH := hdr.orientedSize()
	if opts.KeepOrientation {
		dispW, dispH = int(hdr.width), int(hdr.height)
	}
	intrW, intrH := dispW, dispH
	if hdr.haveIntrSize {
		intrW, intrH = int(hdr.intrWidth), int(hdr.intrHeight)
		if !opts.KeepOrientation && hdr.orientation >= OrientationTranspose {
			intrW, intrH = intrH, intrW
		}
	}
	info := Info{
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
		ExtraChannels:      append([]ExtraChannelInfo(nil), hdr.extraChannels...),
		HavePreview:        hdr.havePreview,
		Preview:            hdr.preview,
		HaveAnimation:      hdr.haveAnimation,
		Animation:          hdr.animation,
		Exif:               append([]byte(nil), pc.exif...),
		Exifs:              pc.exifs,
		ExifTIFFOffset:     pc.exifTIFFOffset,
		XML:                pc.xml,
		JUMBF:              pc.jumbf,
		FrameIndex:         pc.frameIndex,
		GainMap:            pc.gainMap,
		HasJPEGReconstruct: len(pc.jbrd) > 0,
		Boxes:              pc.boxes,
	}
	return &Decoder{
		opts:        opts,
		container:   pc,
		header:      hdr,
		info:        info,
		framesStart: framesStart,
	}, nil
}

// Close 关闭解码器并释放内部引用
// 返回: error 始终返回nil
func (d *Decoder) Close() error {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.closed = true
	d.container = nil
	d.header = nil
	return nil
}

// Info 返回已解析的图像与容器元信息
// 返回: Info 图像与容器元信息
func (d *Decoder) Info() Info {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.info
}

// Config 返回标准库image.Config摘要
// 返回: image.Config 包含颜色模型与显示尺寸的图像配置
func (d *Decoder) Config() image.Config {
	info := d.Info()
	var cm color.Model
	alphaIdx := -1
	blackIdx := -1
	var premul bool
	for i, ec := range info.ExtraChannels {
		if ec.Type == ExtraChannelAlpha && alphaIdx < 0 {
			alphaIdx = i
			premul = ec.AlphaAssociated
		} else if ec.Type == ExtraChannelBlack && blackIdx < 0 {
			blackIdx = i
		}
	}
	highDepth := info.BitDepth.FloatSample || info.BitDepth.BitsPerSample > 8
	switch {
	case info.ColorEncoding.ColorSpace == ColorSpaceGray && alphaIdx < 0:
		if highDepth {
			cm = color.Gray16Model
		} else {
			cm = color.GrayModel
		}
	case blackIdx >= 0 && alphaIdx < 0 && !highDepth:
		cm = color.CMYKModel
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
		Width:      info.Width,
		Height:     info.Height,
	}
}

// Frames 仅扫描所有帧头并返回帧元信息列表，不解码像素数据
// 返回: []FrameInfo 帧元信息列表, error 解码器已关闭、超限或解析错误
func (d *Decoder) Frames() ([]FrameInfo, error) {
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
	br := newBitReader(pc.codestream[start:])
	if hdr.havePreview {
		pfh, err := readFrameHeader(br, hdr, true)
		if err != nil {
			return nil, err
		}
		_, _, nSec, err := checkFrameLimits(opts.Limits, hdr, pfh)
		if err != nil {
			return nil, err
		}
		ptoc, err := readFrameTOC(br, nSec)
		if err != nil {
			return nil, err
		}
		if _, err := br.readBytesAligned(int(ptoc.totalLen)); err != nil {
			return nil, err
		}
	}
	var out []FrameInfo
	for {
		fh, err := readFrameHeader(br, hdr, false)
		if err != nil {
			return nil, err
		}
		_, _, numSections, err := checkFrameLimits(opts.Limits, hdr, fh)
		if err != nil {
			return nil, err
		}
		toc, err := readFrameTOC(br, numSections)
		if err != nil {
			return nil, err
		}
		if _, err := br.readBytesAligned(int(toc.totalLen)); err != nil {
			return nil, err
		}
		out = append(out, fh.toInfo())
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
	return decodeCodestreamFramesStream(ctx, pc.codestream[start:], hdr, opts, true, fn)
}

// DecodeAll 解码所有可见帧并返回完整动画序列
// 入参: ctx 用于取消控制的Context
// 返回: *Animation 包含元信息与所有可见帧的动画对象, error 解码器已关闭或解码错误
func (d *Decoder) DecodeAll(ctx context.Context) (*Animation, error) {
	ctx = normalizeContext(ctx)
	d.mu.Lock()
	if d.closed {
		d.mu.Unlock()
		return nil, ErrClosed
	}
	pc := d.container
	hdr := d.header
	opts := d.opts
	info := d.info
	start := d.framesStart
	d.mu.Unlock()
	var frames []Frame
	err := decodeCodestreamFramesStream(ctx, pc.codestream[start:], hdr, opts, true, func(f Frame) error {
		frames = append(frames, f)
		return nil
	})
	if err != nil {
		return nil, err
	}
	return &Animation{Info: info, Frames: frames}, nil
}

// DecodeRaster 解码主图像（首帧或合成静态图）并返回高精度Raster
// 入参: ctx 用于取消控制的Context
// 返回: *Raster 主图像光栅数据, error 解码器已关闭或解码错误
func (d *Decoder) DecodeRaster(ctx context.Context) (*Raster, error) {
	ctx = normalizeContext(ctx)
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
	var first *Raster
	err := decodeCodestreamFramesStream(ctx, pc.codestream[start:], hdr, opts, false, func(f Frame) error {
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

// DecodeImage 解码主图像并转换为标准库image.Image
// 入参: ctx 用于取消控制的Context
// 返回: image.Image 标准库图像对象, error 解码错误
func (d *Decoder) DecodeImage(ctx context.Context) (image.Image, error) {
	r, err := d.DecodeRaster(ctx)
	if err != nil {
		return nil, err
	}
	return r.Image(), nil
}

// DecodePreview 解码内嵌预览帧，无预览帧或设置了SkipPreview时返回nil
// 入参: ctx 用于取消控制的Context
// 返回: *Raster 预览帧光栅数据, error 解码器已关闭或解码错误
func (d *Decoder) DecodePreview(ctx context.Context) (*Raster, error) {
	ctx = normalizeContext(ctx)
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
	br := newBitReader(pc.codestream[start:])
	pfh, err := readFrameHeader(br, hdr, true)
	if err != nil {
		return nil, err
	}
	numGroups, numLFGroups, numSections, err := checkFrameLimits(opts.Limits, hdr, pfh)
	if err != nil {
		return nil, err
	}
	ptoc, err := readFrameTOC(br, numSections)
	if err != nil {
		return nil, err
	}
	payload, err := br.readBytesAligned(int(ptoc.totalLen))
	if err != nil {
		return nil, err
	}
	prevHdr := *hdr
	prevHdr.width = pfh.width
	prevHdr.height = pfh.height
	pfh.isLast = true
	pfh.normalFrame = true
	var st decodeSessionState
	return decodeSingleFrame(ctx, payload, pfh, ptoc, numGroups, numLFGroups, numSections, &prevHdr, &st, opts)
}

// DecodeGainMap 解码ISO/IEC 18181-2 jhgm盒中内嵌的HDR增益图图像，无增益图时返回nil
// 入参: ctx 用于取消控制的Context
// 返回: *Raster 增益图光栅数据, error 解码器已关闭、嵌套非法或解码错误
func (d *Decoder) DecodeGainMap(ctx context.Context) (*Raster, error) {
	ctx = normalizeContext(ctx)
	d.mu.Lock()
	if d.closed {
		d.mu.Unlock()
		return nil, ErrClosed
	}
	pc := d.container
	opts := d.opts
	d.mu.Unlock()
	if pc.gainMap == nil || len(pc.gainMap.Codestream) == 0 {
		return nil, nil
	}
	gmDec, err := newDecoderFromBytes(ctx, pc.gainMap.Codestream, opts)
	if err != nil {
		return nil, err
	}
	defer gmDec.Close()
	if gmDec.Info().GainMap != nil {
		return nil, formatErr("jhgm", "embedded gain map must not contain another jhgm box")
	}
	return gmDec.DecodeRaster(ctx)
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
	pixels := uint64(fh.width) * uint64(fh.height)
	codedPixels := uint64(codedW) * uint64(codedH)
	if uint64(fh.width) > 0 && uint64(fh.height) > maxIntU/uint64(fh.width) {
		return 0, 0, 0, formatErr("frame", "frame pixel count overflow")
	}
	bytesPerPixel := numChans * 8
	if fh.encoding == EncodingVarDCT {
		bytesPerPixel += 16
	}
	estMem := max(pixels, codedPixels)*bytesPerPixel + nsec*24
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
		}
	}
	for i := range 3 {
		weights[i] /= 128.0
	}
	return weights, nil
}

// decodeCodestreamFramesStream 按序遍历码流中的所有帧、解码可见帧并通过回调流式输出
// 入参: ctx 用于取消控制的Context, data 帧区原始字节数据, hdr 码流头配置, opts 解码选项, needImage 是否同步生成image.Image, fn 可见帧输出回调函数
// 返回: error 解码错误或回调函数返回的错误
func decodeCodestreamFramesStream(ctx context.Context, data []byte, hdr *codestreamHeader, opts DecodeOptions, needImage bool, fn func(Frame) error) error {
	br := newBitReader(data)
	if hdr.havePreview {
		pfh, err := readFrameHeader(br, hdr, true)
		if err != nil {
			return err
		}
		_, _, nSec, err := checkFrameLimits(opts.Limits, hdr, pfh)
		if err != nil {
			return err
		}
		ptoc, err := readFrameTOC(br, nSec)
		if err != nil {
			return err
		}
		if _, err := br.readBytesAligned(int(ptoc.totalLen)); err != nil {
			return err
		}
	}
	var st decodeSessionState
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		fh, err := readFrameHeader(br, hdr, false)
		if err != nil {
			return err
		}
		numGroups, numLFGroups, numSections, err := checkFrameLimits(opts.Limits, hdr, fh)
		if err != nil {
			return err
		}
		toc, err := readFrameTOC(br, numSections)
		if err != nil {
			return err
		}
		payload, err := br.readBytesAligned(int(toc.totalLen))
		if err != nil {
			return err
		}
		isVisible := fh.normalFrame && (fh.duration > 0 || fh.isLast)
		if isVisible {
			st.visFrameIdx++
			st.invisFrameIdx = 0
		} else {
			st.invisFrameIdx++
		}
		raster, err := decodeSingleFrame(ctx, payload, fh, toc, numGroups, numLFGroups, numSections, hdr, &st, opts)
		if err != nil {
			return err
		}
		if isVisible && raster != nil {
			var img image.Image
			if needImage {
				img = raster.Image()
			}
			if err := fn(Frame{
				Raster:   raster,
				Image:    img,
				Duration: fh.duration,
				Timecode: fh.timecode,
				Name:     fh.name,
				Blend:    fh.blendingInfo,
				X0:       int(fh.x0),
				Y0:       int(fh.y0),
			}); err != nil {
				return err
			}
		}
		if fh.isLast {
			break
		}
	}
	return nil
}

// decodeSingleFrame 解码单个JXL帧的VarDCT或Modular载荷，执行恢复滤波、上采样、特效渲染、色彩转换与画布混合
// 入参: ctx 用于取消控制的Context, payload 当前帧TOC之后的分段载荷字节, fh 帧头配置, toc 帧TOC目录, numGroups 分组总数, numLFGroups LF分组总数, numSections TOC分段总数, hdr 码流头配置, st 多帧解码会话状态, opts 解码选项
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
) (*Raster, error) {
	codedW, codedH := fh.codedSize()
	sectionReader := func(secIdx int) *bitReader {
		off := toc.offsets[secIdx]
		sz := uint64(toc.sizes[secIdx])
		return newBitReader(payload[off : off+sz])
	}
	singleSection := numSections == 1
	var sharedBR *bitReader
	if singleSection {
		sharedBR = sectionReader(0)
	}
	getBR := func(secIdx int) *bitReader {
		if singleSection {
			return sharedBR
		}
		return sectionReader(secIdx)
	}
	lfGlobalBR := getBR(0)
	var patches []patchEntry
	var splines *splinesData
	var noise noiseParams
	var err error
	if fh.flags&FlagPatches != 0 {
		patches, err = decodePatches(lfGlobalBR, hdr, opts.Limits)
		if err != nil {
			return nil, err
		}
	}
	if fh.flags&FlagSplines != 0 {
		splines, err = decodeSplines(lfGlobalBR, opts.Limits)
		if err != nil {
			return nil, err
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
		vd = initVarDCTFrameData(fh, lfDequant, q, bctx, corr, false)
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
		globalTree, err = decodeMATree(lfGlobalBR)
		if err != nil {
			return nil, err
		}
	}
	gmod := initGlobalModularImage(hdr, fh)
	if err := decodeModularSubstream(lfGlobalBR, gmod, globalTree, 0, fh.groupDim(), false); err != nil {
		return nil, err
	}
	if vd != nil && fh.flags&FlagUseLFFrame != 0 {
		if fh.lfLevel >= 4 {
			return nil, formatErr("vardct", "invalid LF frame level")
		}
		lfBuf := st.lfFrames[fh.lfLevel]
		if lfBuf == nil || len(lfBuf.planes) < 3 || lfBuf.width <= 0 || lfBuf.height <= 0 {
			return nil, formatErr("vardct", "missing referenced LF frame")
		}
		for c := range 3 {
			if len(lfBuf.planes[c]) < lfBuf.width*lfBuf.height {
				return nil, formatErr("vardct", "corrupted referenced LF frame")
			}
			cw, ch := vd.lfBlocksW[c], vd.lfBlocksH[c]
			for y := range ch {
				sy := min(y, lfBuf.height-1)
				for x := range cw {
					sx := min(x, lfBuf.width-1)
					vd.lfPlanes[c][y*cw+x] = float64(lfBuf.planes[c][sy*lfBuf.width+sx])
				}
			}
		}
	}
	if singleSection {
		if vd != nil {
			if err := decodeVarDCTLFGroup(sharedBR, vd, gmod, globalTree, fh, hdr, 0, numLFGroups); err != nil {
				return nil, err
			}
			applyAdaptiveLFSmoothing(vd, fh)
			dm, err := readDequantMatrices(sharedBR, globalTree, numLFGroups, int(hdr.bitDepth.BitsPerSample))
			if err != nil {
				return nil, err
			}
			vd.dequant = dm
			npBits := int(ceilLog2(uint32(numGroups)))
			npVal, err := sharedBR.readBits(npBits)
			if err != nil {
				return nil, err
			}
			vd.numPresets = int(npVal) + 1
			vd.hfPasses = make([]hfPassData, fh.passes.NumPasses)
			for p := range int(fh.passes.NumPasses) {
				vd.hfPasses[p], err = readHFPass(sharedBR, vd.numPresets, vd.bctx.numBlockCtx)
				if err != nil {
					return nil, err
				}
			}
			if err := decodeVarDCTPassGroup(sharedBR, vd, fh, 0, 0); err != nil {
				return nil, err
			}
			if err := decodeModularGroup(sharedBR, gmod, globalTree, fh, 0, 0, numGroups, numLFGroups); err != nil {
				return nil, err
			}
		} else {
			if err := decodeModularLFGroup(sharedBR, gmod, globalTree, fh, 0, numLFGroups); err != nil {
				return nil, err
			}
			if err := decodeModularGroup(sharedBR, gmod, globalTree, fh, 0, 0, numGroups, numLFGroups); err != nil {
				return nil, err
			}
		}
	} else {
		for lfg := range numLFGroups {
			lbr := getBR(1 + lfg)
			if vd != nil {
				if err := decodeVarDCTLFGroup(lbr, vd, gmod, globalTree, fh, hdr, lfg, numLFGroups); err != nil {
					return nil, err
				}
			} else {
				if err := decodeModularLFGroup(lbr, gmod, globalTree, fh, lfg, numLFGroups); err != nil {
					return nil, err
				}
			}
		}
		for i := gmod.nbMetaChannels; i < len(gmod.channels); i++ {
			if gmod.channels[i].hshift >= 3 && gmod.channels[i].vshift >= 3 {
				gmod.channels[i].decoded = true
			}
		}
		if vd != nil {
			applyAdaptiveLFSmoothing(vd, fh)
			hfGlobalBR := getBR(1 + numLFGroups)
			dm, err := readDequantMatrices(hfGlobalBR, globalTree, numLFGroups, int(hdr.bitDepth.BitsPerSample))
			if err != nil {
				return nil, err
			}
			vd.dequant = dm
			npBits := int(ceilLog2(uint32(numGroups)))
			npVal, err := hfGlobalBR.readBits(npBits)
			if err != nil {
				return nil, err
			}
			vd.numPresets = int(npVal) + 1
			vd.hfPasses = make([]hfPassData, fh.passes.NumPasses)
			for p := range int(fh.passes.NumPasses) {
				vd.hfPasses[p], err = readHFPass(hfGlobalBR, vd.numPresets, vd.bctx.numBlockCtx)
				if err != nil {
					return nil, err
				}
			}
		}
		maxPasses := int(fh.passes.NumPasses)
		if opts.MaxPasses > 0 && opts.MaxPasses < maxPasses {
			maxPasses = opts.MaxPasses
		}
		for p := range maxPasses {
			passBase := 2 + numLFGroups + p*numGroups
			for i := gmod.nbMetaChannels; i < len(gmod.channels); i++ {
				if !gmod.channels[i].decoded && gmod.channels[i].data == nil {
					gmod.channels[i].data = make([]int32, gmod.channels[i].w*gmod.channels[i].h)
				}
			}
			if err := runWorkers(ctx, opts.Workers, numGroups, func(_ context.Context, g int) error {
				pbr := getBR(passBase + g)
				if vd != nil {
					if err := decodeVarDCTPassGroup(pbr, vd, fh, p, g); err != nil {
						return err
					}
				}
				return decodeModularGroup(pbr, gmod, globalTree, fh, p, g, numGroups, numLFGroups)
			}); err != nil {
				return nil, err
			}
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
		fh.flags&(FlagPatches|FlagSplines|FlagNoise) == 0 && fh.resetsCanvas && fh.frameType == FrameRegular
	if preserveInt {
		rawIntPlanes = make([][]int32, numColor+numExtra)
	}
	extraModStart := numColor
	if vd != nil {
		extraModStart = 0
		vp, vws, vhs, err := reconstructVarDCTPlanes(ctx, vd, fh, hdr, opts.Workers)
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
			mx, my, mb := lfDequant[0], lfDequant[1], lfDequant[2]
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
				if fh.doYCbCr {
					scale := float32(1.0 / float64((uint64(1)<<hdr.bitDepth.BitsPerSample)-1))
					for i := range p {
						p[i] = float32(ch.data[i]) * scale
					}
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
		if numColor == 3 {
			applyGaborish(planes, codedW, codedH, fh.restoration)
			if vd != nil {
				applyEPF(planes, codedW, codedH, fh.restoration, true, vd.sigmaMap, vd.blocksW)
			} else {
				applyEPF(planes, codedW, codedH, fh.restoration, false, nil, 0)
			}
		} else if numColor == 1 {
			c0 := append([]float32(nil), planes[0]...)
			c2 := append([]float32(nil), planes[0]...)
			tri := [][]float32{c0, planes[0], c2}
			applyGaborish(tri, codedW, codedH, fh.restoration)
			applyEPF(tri, codedW, codedH, fh.restoration, false, nil, 0)
			planes[0] = tri[1]
		}
	}
	if fh.lfLevel > 0 {
		st.lfFrames[fh.lfLevel-1] = &refFrameBuffer{width: codedW, height: codedH, planes: planes}
		return nil, nil
	}
	frameW := int(fh.width)
	frameH := int(fh.height)
	if fh.upsampling > 1 {
		var wts []float32
		switch fh.upsampling {
		case 2:
			wts = hdr.up2Weights[:]
		case 4:
			wts = hdr.up4Weights[:]
		case 8:
			wts = hdr.up8Weights[:]
		}
		for c := range numColor {
			planes[c] = upsampleNonSeparable(planes[c], ws[c], hs[c], int(fh.upsampling), frameW, frameH, wts)
			ws[c], hs[c] = frameW, frameH
		}
	}
	for e := range numExtra {
		f := int(fh.ecUpsampling[e]) << hdr.extraChannels[e].DimShift
		if f > 1 {
			var wts []float32
			switch f {
			case 2:
				wts = hdr.up2Weights[:]
			case 4:
				wts = hdr.up4Weights[:]
			case 8:
				wts = hdr.up8Weights[:]
			default:
				wts = hdr.up8Weights[:]
			}
			chIdx := numColor + e
			planes[chIdx] = upsampleNonSeparable(planes[chIdx], ws[chIdx], hs[chIdx], f, frameW, frameH, wts)
			ws[chIdx], hs[chIdx] = frameW, frameH
		}
	}
	if len(patches) > 0 {
		if err := renderPatches(planes, frameW, frameH, patches, st.refs, hdr); err != nil {
			return nil, err
		}
	}
	if splines != nil {
		renderSplines(planes, frameW, frameH, splines)
	}
	if fh.flags&FlagNoise != 0 {
		renderNoise(planes, frameW, frameH, fh.groupDim(), noise, st.visFrameIdx, st.invisFrameIdx, baseCorrX, baseCorrB)
	}
	if fh.saveBeforeCT && (fh.frameType == FrameReferenceOnly || fh.canReference) {
		cp := make([][]float32, len(planes))
		for i, p := range planes {
			cp[i] = append([]float32(nil), p...)
		}
		st.refs[fh.saveAsReference] = &refFrameBuffer{width: frameW, height: frameH, planes: cp}
		if fh.frameType == FrameReferenceOnly {
			return nil, nil
		}
	}
	if hdr.xybEncoded {
		applyXYBToTargetColor(planes, hdr)
		if hdr.colorEncoding.ColorSpace == ColorSpaceGray && !hdr.colorEncoding.WantICC {
			nextPlanes := make([][]float32, 1+numExtra)
			nextPlanes[0] = planes[0]
			copy(nextPlanes[1:], planes[3:])
			planes = nextPlanes
			numColor = 1
		}
	} else if fh.doYCbCr {
		ycbcrToRGB(planes[0], planes[1], planes[2])
	}
	if fh.frameType == FrameReferenceOnly {
		cp := make([][]float32, len(planes))
		for i, p := range planes {
			cp[i] = append([]float32(nil), p...)
		}
		st.refs[fh.saveAsReference] = &refFrameBuffer{width: frameW, height: frameH, planes: cp}
		return nil, nil
	}
	canvas := blendFrameToCanvas(planes, fh, hdr, st.refs)
	if fh.canReference && !fh.saveBeforeCT {
		cp := make([][]float32, len(canvas))
		for i, p := range canvas {
			cp[i] = append([]float32(nil), p...)
		}
		st.refs[fh.saveAsReference] = &refFrameBuffer{width: int(hdr.width), height: int(hdr.height), planes: cp}
	}
	isVisible := fh.normalFrame && (fh.duration > 0 || fh.isLast)
	if !isVisible {
		return nil, nil
	}
	if opts.RenderSpotColor {
		renderSpotColors(canvas, hdr)
	}
	outW, outH := int(hdr.width), int(hdr.height)
	if !opts.KeepOrientation && hdr.orientation > OrientationIdentity {
		for i := range canvas {
			canvas[i], outW, outH = applyOrientationPlane(canvas[i], int(hdr.width), int(hdr.height), hdr.orientation)
		}
		if rawIntPlanes != nil {
			for i := range rawIntPlanes {
				rawIntPlanes[i], _, _ = applyOrientationIntPlane(rawIntPlanes[i], int(hdr.width), int(hdr.height), hdr.orientation)
			}
		}
	}
	return &Raster{
		Width:         outW,
		Height:        outH,
		ColorChannels: hdr.colorChannels(),
		BitDepth:      hdr.bitDepth,
		ColorEncoding: hdr.colorEncoding,
		ICCProfile:    append([]byte(nil), hdr.iccProfile...),
		ExtraChannels: append([]ExtraChannelInfo(nil), hdr.extraChannels...),
		Planes:        canvas,
		IntPlanes:     rawIntPlanes,
	}, nil
}
