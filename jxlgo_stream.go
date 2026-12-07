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
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"io"
	"math/bits"
	"strings"
	"sync"
)

// PushDecoder 表示支持增量分片喂入的Push流式JXL解码器，适用于网络流渐进渲染与逐帧动画流式解包
type PushDecoder struct {
	stepMu             sync.Mutex
	mu                 sync.Mutex
	opts               DecodeOptions
	buf                []byte
	eof                bool
	closed             bool
	infoSent           bool
	previewSent        bool
	allFramesEmitted   bool
	done               bool
	info               *Info
	preview            *Raster
	raster             *Raster
	curFrame           *Frame
	emittedFrames      int
	lastAttemptLen     int
	lastProgressiveLen int
	lastCompleteLen    int
	eofFinalized       bool
}

// StreamEncoder 表示支持单帧前瞻的流式逐帧动画编码器，每推入新帧即编码并释放上一帧像素内存
type StreamEncoder struct {
	mu              sync.Mutex
	w               io.Writer
	info            Info
	opts            EncodeOptions
	closed          bool
	initialized     bool
	stickyErr       error
	useModular      bool
	useXYB          bool
	exceedsLevel5   bool
	needContainer   bool
	streamContainer bool
	jxlpIdx         uint32
	canvasW         int
	canvasH         int
	hdr             *codestreamHeader
	protoColorCh    int
	protoBitDepth   BitDepth
	protoExtra      []ExtraChannelInfo
	alphaIdx        int
	csBuf           bytes.Buffer
	writtenBytes    uint64
	pending         *streamPendingFrame
	frameCount      int
	savedSlot       [4]bool
	userSlot        [4]bool
	idxEntries      []streamIndexEntry
	accDur          uint64
	accFrames       uint64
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

// NewPushDecoder 创建新的增量Push流式JXL解码器
// 入参: opts 可选解码选项
// 返回: *PushDecoder 初始化后的流式解码器
func NewPushDecoder(opts *DecodeOptions) *PushDecoder {
	var o DecodeOptions
	if opts != nil {
		o = *opts
	}
	return &PushDecoder{opts: o}
}

// Feed 向PushDecoder追加一段新的输入字节切片并受Limits.MaxInputBytes与MaxMemoryBytes约束
// 入参: chunk 新到达的压缩字节片段
// 返回: error 解码器已关闭、输入已结束或超出资源限制时返回错误
func (p *PushDecoder) Feed(chunk []byte) error {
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
	total, carry := bits.Add64(uint64(len(p.buf)), uint64(len(chunk)), 0)
	if carry != 0 {
		return formatErr("stream", "input buffer overflow")
	}
	if err := checkLimitsInput(p.opts.Limits, total); err != nil {
		return err
	}
	if err := checkLimitsMemory(p.opts.Limits, total, "push decoder buffer"); err != nil {
		return err
	}
	p.buf = append(p.buf, chunk...)
	return nil
}

// FinishInput 通知PushDecoder输入流已到达末尾，后续Step将执行最终完整解码
func (p *PushDecoder) FinishInput() {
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
	p.stepMu.Lock()
	defer p.stepMu.Unlock()
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return StreamNeedMoreInput, ErrClosed
	}
	if p.done {
		needTailRefresh := detectFormat(p.buf) == FormatContainer && (len(p.buf) > p.lastCompleteLen || (p.eof && !p.eofFinalized))
		if !needTailRefresh {
			p.mu.Unlock()
			return StreamComplete, nil
		}
		tailBuf := p.buf[:len(p.buf):len(p.buf)]
		tailEOF := p.eof
		tailOpts := p.opts
		p.mu.Unlock()
		parseOpts := tailOpts
		parseOpts.AllowPartialFiles = tailEOF && tailOpts.AllowPartialFiles
		dec, err := newDecoderFromBytes(ctx, tailBuf, parseOpts)
		if err != nil {
			if !tailEOF && pushIsIncompleteErr(err) {
				return StreamNeedMoreInput, nil
			}
			return StreamNeedMoreInput, err
		}
		info := dec.Info()
		p.mu.Lock()
		if p.closed {
			p.mu.Unlock()
			return StreamNeedMoreInput, ErrClosed
		}
		p.info = &info
		p.lastCompleteLen = len(tailBuf)
		p.eofFinalized = tailEOF
		p.mu.Unlock()
		return StreamComplete, nil
	}
	buf := p.buf[:len(p.buf):len(p.buf)]
	eof := p.eof
	infoSent := p.infoSent
	previewSent := p.previewSent
	allFramesEmitted := p.allFramesEmitted
	emittedFrames := p.emittedFrames
	lastAttempt := p.lastAttemptLen
	lastProg := p.lastProgressiveLen
	opts := p.opts
	var curInfo Info
	if p.info != nil {
		curInfo = *p.info
	}
	p.mu.Unlock()
	if !infoSent {
		if len(buf) == 0 {
			if eof {
				return StreamNeedMoreInput, formatErr("stream", "empty input")
			}
			return StreamNeedMoreInput, nil
		}
		sigReady, sigErr := pushCheckSignaturePrefix(buf, eof)
		if sigErr != nil {
			return StreamNeedMoreInput, sigErr
		}
		if !sigReady {
			return StreamNeedMoreInput, nil
		}
		hdrOpts := opts
		hdrOpts.AllowPartialFiles = !eof
		dec, err := newDecoderFromBytes(ctx, buf, hdrOpts)
		if err != nil {
			if !eof && pushIsIncompleteErr(err) {
				return StreamNeedMoreInput, nil
			}
			return StreamNeedMoreInput, err
		}
		info := dec.Info()
		p.mu.Lock()
		if p.closed {
			p.mu.Unlock()
			return StreamNeedMoreInput, ErrClosed
		}
		p.info = &info
		p.infoSent = true
		p.mu.Unlock()
		return StreamBasicInfo, nil
	}
	if allFramesEmitted {
		var refreshed *Info
		if detectFormat(buf) == FormatContainer {
			parseOpts := opts
			parseOpts.AllowPartialFiles = eof && opts.AllowPartialFiles
			dec, err := newDecoderFromBytes(ctx, buf, parseOpts)
			if err != nil {
				if !eof && pushIsIncompleteErr(err) {
					return StreamNeedMoreInput, nil
				}
				return StreamNeedMoreInput, err
			}
			inf := dec.Info()
			refreshed = &inf
		}
		p.mu.Lock()
		if p.closed {
			p.mu.Unlock()
			return StreamNeedMoreInput, ErrClosed
		}
		if refreshed != nil {
			p.info = refreshed
		}
		p.done = true
		p.lastCompleteLen = len(buf)
		p.eofFinalized = eof
		p.mu.Unlock()
		return StreamComplete, nil
	}
	if curInfo.HavePreview && !opts.SkipPreview && !previewSent {
		prev, ready, err := pushTryDecodePreview(ctx, buf, opts, eof)
		if err != nil {
			return StreamNeedMoreInput, err
		}
		if ready {
			p.mu.Lock()
			if p.closed {
				p.mu.Unlock()
				return StreamNeedMoreInput, ErrClosed
			}
			p.preview = prev
			if p.raster == nil {
				p.raster = prev
			}
			p.previewSent = true
			p.mu.Unlock()
			return StreamPreview, nil
		}
		if !eof {
			return StreamNeedMoreInput, nil
		}
	}
	if curInfo.HaveAnimation || opts.Uncoalesced {
		if !eof && len(buf) == lastAttempt {
			return StreamNeedMoreInput, nil
		}
		fr, info, hasMoreComplete, streamDone, err := pushTryDecodeAnimFrame(ctx, buf, opts, eof, emittedFrames)
		if err != nil {
			if !eof && pushIsIncompleteErr(err) {
				p.mu.Lock()
				p.lastAttemptLen = len(buf)
				p.mu.Unlock()
				return StreamNeedMoreInput, nil
			}
			return StreamNeedMoreInput, err
		}
		if fr != nil {
			p.mu.Lock()
			if p.closed {
				p.mu.Unlock()
				return StreamNeedMoreInput, ErrClosed
			}
			if info != nil {
				p.info = info
			}
			cp := *fr
			p.curFrame = &cp
			p.raster = cp.Raster
			p.emittedFrames = emittedFrames + 1
			if streamDone {
				p.allFramesEmitted = true
			}
			if !hasMoreComplete && !streamDone {
				p.lastAttemptLen = len(buf)
			}
			p.mu.Unlock()
			return StreamFrame, nil
		}
		if streamDone || eof {
			p.mu.Lock()
			if p.closed {
				p.mu.Unlock()
				return StreamNeedMoreInput, ErrClosed
			}
			if info != nil {
				p.info = info
			}
			p.done = true
			p.lastCompleteLen = len(buf)
			p.eofFinalized = eof
			p.mu.Unlock()
			return StreamComplete, nil
		}
		p.mu.Lock()
		p.lastAttemptLen = len(buf)
		p.mu.Unlock()
		return StreamNeedMoreInput, nil
	}
	if !eof && len(buf) == lastAttempt {
		return StreamNeedMoreInput, nil
	}
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return StreamNeedMoreInput, ErrClosed
	}
	p.lastAttemptLen = len(buf)
	p.mu.Unlock()
	if eof {
		dec, err := newDecoderFromBytes(ctx, buf, opts)
		if err != nil {
			return StreamNeedMoreInput, err
		}
		r, err := dec.DecodeRaster(ctx)
		if err != nil {
			return StreamNeedMoreInput, err
		}
		info := dec.Info()
		p.mu.Lock()
		if p.closed {
			p.mu.Unlock()
			return StreamNeedMoreInput, ErrClosed
		}
		p.info = &info
		p.raster = r
		p.curFrame = &Frame{Raster: r, Image: r.Image()}
		p.done = true
		p.lastCompleteLen = len(buf)
		p.eofFinalized = true
		p.mu.Unlock()
		return StreamComplete, nil
	}
	fmtKind := detectFormat(buf)
	isFull := (fmtKind == FormatCodestream && isCompleteBareCodestream(buf, opts)) ||
		(fmtKind == FormatContainer && isCompleteContainer(buf, opts))
	if isFull {
		dec, err := newDecoderFromBytes(ctx, buf, opts)
		if err == nil {
			r, derr := dec.DecodeRaster(ctx)
			if derr == nil {
				info := dec.Info()
				p.mu.Lock()
				if p.closed {
					p.mu.Unlock()
					return StreamNeedMoreInput, ErrClosed
				}
				p.info = &info
				p.raster = r
				p.curFrame = &Frame{Raster: r, Image: r.Image()}
				p.done = true
				p.lastCompleteLen = len(buf)
				p.eofFinalized = false
				p.mu.Unlock()
				return StreamComplete, nil
			}
			if !pushIsIncompleteErr(derr) {
				return StreamNeedMoreInput, derr
			}
		} else if !pushIsIncompleteErr(err) {
			return StreamNeedMoreInput, err
		}
	}
	partOpts := opts
	partOpts.AllowPartialFiles = true
	dec, err := newDecoderFromBytes(ctx, buf, partOpts)
	if err != nil {
		if pushIsIncompleteErr(err) {
			return StreamNeedMoreInput, nil
		}
		return StreamNeedMoreInput, err
	}
	availCS := len(dec.container.codestream)
	if availCS <= lastProg {
		return StreamNeedMoreInput, nil
	}
	if !hasProgressivePayload(dec.container.codestream[dec.framesStart:], dec.header, partOpts) {
		return StreamNeedMoreInput, nil
	}
	r, err := dec.DecodeRaster(ctx)
	if err != nil {
		if pushIsIncompleteErr(err) {
			return StreamNeedMoreInput, nil
		}
		return StreamNeedMoreInput, err
	}
	info := dec.Info()
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return StreamNeedMoreInput, ErrClosed
	}
	p.info = &info
	p.raster = r
	p.lastProgressiveLen = availCS
	p.mu.Unlock()
	return StreamProgressive, nil
}

// Info 返回当前已解析的图像与容器元信息副本，在StreamBasicInfo之前返回nil
// 返回: *Info 图像元信息指针（未就绪时为nil）
func (p *PushDecoder) Info() *Info {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.info == nil {
		return nil
	}
	cp := cloneInfo(*p.info)
	return &cp
}

// Preview 返回当前已解码的内嵌预览帧光栅图像，未就绪或无预览时返回nil
// 返回: *Raster 预览帧光栅图像
func (p *PushDecoder) Preview() *Raster {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.preview
}

// Frame 返回当前最新产出的完整动画帧或主图帧副本，未就绪时返回nil
// 返回: *Frame 最新解码帧指针
func (p *PushDecoder) Frame() *Frame {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.curFrame == nil {
		return nil
	}
	cp := *p.curFrame
	return &cp
}

// Raster 返回当前最新解码得到的渐进草图或完整高精度光栅图像，未就绪时返回nil
// 返回: *Raster 最新光栅图像（未就绪时为nil）
func (p *PushDecoder) Raster() *Raster {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.raster
}

// FlushInto 将当前最新渐进或完整光栅图像直接打包写入目标交错像素缓冲dst
// 入参: dst 目标交错像素缓冲
// 返回: error 未解码出图像、解码器已关闭或缓冲参数错误
func (p *PushDecoder) FlushInto(dst *PixelBuffer) error {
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

// Reset 重置PushDecoder内部缓冲与状态机以便复用同一实例解码新的输入流
func (p *PushDecoder) Reset() {
	p.stepMu.Lock()
	defer p.stepMu.Unlock()
	p.mu.Lock()
	defer p.mu.Unlock()
	p.buf = p.buf[:0]
	p.eof = false
	p.closed = false
	p.infoSent = false
	p.previewSent = false
	p.allFramesEmitted = false
	p.done = false
	p.info = nil
	p.preview = nil
	p.raster = nil
	p.curFrame = nil
	p.emittedFrames = 0
	p.lastAttemptLen = 0
	p.lastProgressiveLen = 0
	p.lastCompleteLen = 0
	p.eofFinalized = false
}

// Close 关闭PushDecoder并释放内部输入缓冲与解码缓存
// 返回: error 始终返回nil
func (p *PushDecoder) Close() error {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.closed = true
	p.buf = nil
	p.info = nil
	p.preview = nil
	p.raster = nil
	p.curFrame = nil
	return nil
}

// NewStreamEncoder 创建流式逐帧JXL动画编码器，按需直写裸码流或在Close时封装容器与jxli索引
// 入参: w 输出写入器, info 动画画布与时序元信息（宽高为零时自动从首帧推导）, opts 可选编码选项
// 返回: *StreamEncoder 初始化后的流式编码器, error 写入器为空或画布尺寸超限时返回错误
func NewStreamEncoder(w io.Writer, info Info, opts *EncodeOptions) (*StreamEncoder, error) {
	if w == nil {
		return nil, formatErr("encoder", "nil writer")
	}
	var o EncodeOptions
	if opts != nil {
		o = *opts
	}
	if o.Level != 0 && o.Level != 5 && o.Level != 10 {
		return nil, unsupportedErr("container", "unsupported jxll level")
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
		if err := validateGainMap(o.GainMap); err != nil {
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

// AddFrame 向流式编码器推入下一帧并立即编码释放上一待定帧像素内存
// 入参: ctx 取消与超时控制Context, frame 待编码单帧数据、时序与混合配置
// 返回: error 编码器已关闭、通道布局不匹配、超限或编码写入错误
func (se *StreamEncoder) AddFrame(ctx context.Context, frame Frame) error {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return err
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
	var r *Raster
	var err error
	if frame.Raster != nil {
		r = frame.Raster
	} else if frame.Image != nil {
		r, err = RasterFromImage(frame.Image)
		if err != nil {
			return err
		}
	} else {
		return formatErrf("encoder", "frame %d has neither Raster nor Image", se.frameCount)
	}
	if err := validateRasterForEncode(r); err != nil {
		return err
	}
	r = ensureFloatPlanes(r)
	fo := mergeFrameEncodeOptions(se.opts, frame.Options)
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
		if r.BitDepth.BitsPerSample > 0 && se.protoBitDepth.BitsPerSample > 0 && r.BitDepth != se.protoBitDepth {
			return formatErrf("encoder", "frame %d bit depth mismatch", se.frameCount)
		}
		for e, ec := range r.ExtraChannels {
			ec0 := se.protoExtra[e]
			if ec.Type != ec0.Type || ec.AlphaAssociated != ec0.AlphaAssociated || ec.DimShift != ec0.DimShift {
				return formatErrf("encoder", "frame %d extra channel %d metadata mismatch", se.frameCount, e)
			}
			if ec.BitDepth.BitsPerSample > 0 && ec0.BitDepth.BitsPerSample > 0 && ec.BitDepth != ec0.BitDepth {
				return formatErrf("encoder", "frame %d extra channel %d bit depth mismatch", se.frameCount, e)
			}
		}
		r = prepareRasterForEncode(r, fo)
	}
	up := resolveUpsampling(fo.Upsampling)
	effW, effH := r.Width, r.Height
	if fo.AlreadyDownsampled && up > 1 {
		effW *= int(up)
		effH *= int(up)
	}
	haveCrop := frame.X0 != 0 || frame.Y0 != 0 || effW != se.canvasW || effH != se.canvasH
	numExtra := len(se.hdr.extraChannels)
	if len(frame.ECBlend) > numExtra {
		return formatErrf("encoder", "frame %d extra channel blend count exceeds extra channels", se.frameCount)
	}
	pickAutoSlot := func() uint8 {
		for _, s := range [3]uint8{1, 2, 3} {
			if !se.userSlot[s] {
				return s
			}
		}
		return 1
	}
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
				if se.pending.saveRef != 0 {
					bi.Source = se.pending.saveRef
				} else {
					bi.Source = pickAutoSlot()
					autoSrc = true
				}
			}
			if bi.Source != 0 && se.pending.saveRef == 0 && (autoSrc || !se.savedSlot[bi.Source]) {
				se.pending.saveRef = bi.Source
				se.savedSlot[bi.Source] = true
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

// Close 编码并写出最后一帧（isLast=true），在容器模式下同步封装元数据与jxli帧索引盒
// 返回: error 未推入任何帧或最终编码封装写入错误
func (se *StreamEncoder) Close() error {
	return se.CloseContext(context.Background())
}

// CloseContext 使用指定Context控制取消并编码写出最后一帧与容器尾盒
// 入参: ctx 用于取消与超时控制的Context
// 返回: error 取消、未推入任何帧或最终编码封装写入错误
func (se *StreamEncoder) CloseContext(ctx context.Context) error {
	ctx = normalizeContext(ctx)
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
	if se.streamContainer {
		var tail []byte
		for _, b := range se.opts.ExtraBoxes {
			var err error
			tail, err = appendMaybeCompressedBox(tail, b.Type, b.Data, b.Compressed, se.opts.BrotliEffort)
			if err != nil {
				return se.fail(err)
			}
		}
		if len(tail) > 0 {
			if _, err := se.w.Write(tail); err != nil {
				return se.fail(err)
			}
		}
		return nil
	}
	var fi *FrameIndex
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
		fi = &FrameIndex{
			TNum:    se.hdr.animation.TPSDenominator,
			TDen:    se.hdr.animation.TPSNumerator,
			Entries: entries,
		}
	}
	if err := writeEncodedOutput(se.w, se.csBuf.Bytes(), se.hdr, fi, se.opts, se.exceedsLevel5); err != nil {
		return se.fail(err)
	}
	return nil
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

// isCompleteContainer 检查容器缓冲是否已包含完整码流盒及至末帧TOC载荷结束
// 入参: data 容器原始字节切片, opts 解码选项
// 返回: bool 容器与内嵌码流是否均已完整到达
func isCompleteContainer(data []byte, opts DecodeOptions) bool {
	pc, err := parseContainer(data, opts.Limits, false)
	if err != nil {
		return false
	}
	return isCompleteBareCodestream(pc.codestream, opts)
}

// pushTryDecodePreview 尝试从当前增量缓冲解码完整内嵌预览帧
// 入参: ctx 取消控制Context, data 当前累积输入字节, opts 解码选项, eof 输入是否已结束
// 返回: *Raster 预览帧光栅图像, bool 预览帧是否已就绪, error 确定性格式或解码错误
func pushTryDecodePreview(ctx context.Context, data []byte, opts DecodeOptions, eof bool) (*Raster, bool, error) {
	partOpts := opts
	partOpts.AllowPartialFiles = !eof
	dec, err := newDecoderFromBytes(ctx, data, partOpts)
	if err != nil {
		if !eof && pushIsIncompleteErr(err) {
			return nil, false, nil
		}
		return nil, false, err
	}
	cs := dec.container.codestream[dec.framesStart:]
	br := newBitReader(cs)
	pfh, err := readFrameHeader(br, dec.header, true)
	if err != nil {
		if !eof && pushIsIncompleteErr(err) {
			return nil, false, nil
		}
		return nil, false, err
	}
	prevHdr := *dec.header
	prevHdr.width = dec.header.preview.Width
	prevHdr.height = dec.header.preview.Height
	_, _, numSections, err := checkFrameLimits(opts.Limits, &prevHdr, pfh)
	if err != nil {
		return nil, false, err
	}
	ptoc, err := readFrameTOCEx(br, numSections, true)
	if err != nil {
		if !eof && pushIsIncompleteErr(err) {
			return nil, false, nil
		}
		return nil, false, err
	}
	avail := len(br.data) - br.byteOffset()
	if !eof && uint64(avail) < ptoc.totalLen {
		return nil, false, nil
	}
	prevOpts := opts
	prevOpts.AllowPartialFiles = eof && opts.AllowPartialFiles
	dec.opts = prevOpts
	prev, err := dec.DecodePreview(ctx)
	if err != nil {
		if !eof && pushIsIncompleteErr(err) {
			return nil, false, nil
		}
		return nil, false, err
	}
	return prev, prev != nil, nil
}

// pushTryDecodeAnimFrame 检查动画增量缓冲中指定序号的可见帧是否已完整到达并执行解码
// 入参: ctx 取消控制Context, data 当前累积输入字节, opts 解码选项, eof 输入是否已结束, targetIdx 待产出的0起始可见帧序号
// 返回: *Frame 新解码出的可见帧, *Info 最新元信息, bool 缓冲中是否还有更多已完整到达的帧, bool 整个动画是否已到达末帧, error 确定性错误
func pushTryDecodeAnimFrame(ctx context.Context, data []byte, opts DecodeOptions, eof bool, targetIdx int) (*Frame, *Info, bool, bool, error) {
	parseOpts := opts
	parseOpts.AllowPartialFiles = !eof
	dec, err := newDecoderFromBytes(ctx, data, parseOpts)
	if err != nil {
		return nil, nil, false, false, err
	}
	cs := dec.container.codestream[dec.framesStart:]
	br := newBitReader(cs)
	if dec.header.havePreview {
		trunc, err := skipPreviewFrame(br, dec.header, parseOpts)
		if err != nil {
			return nil, nil, false, false, err
		}
		if trunc {
			return nil, nil, false, false, nil
		}
	}
	completeVis := 0
	reachedLast := false
	for {
		fh, err := readFrameHeader(br, dec.header, false)
		if err != nil {
			if !eof && pushIsIncompleteErr(err) {
				break
			}
			return nil, nil, false, false, err
		}
		_, _, numSections, err := checkFrameLimits(opts.Limits, dec.header, fh)
		if err != nil {
			return nil, nil, false, false, err
		}
		toc, err := readFrameTOCEx(br, numSections, true)
		if err != nil {
			if !eof && pushIsIncompleteErr(err) {
				break
			}
			return nil, nil, false, false, err
		}
		avail := len(br.data) - br.byteOffset()
		partialTrunc := false
		if uint64(avail) < toc.totalLen {
			if !eof {
				break
			}
			if !opts.AllowPartialFiles {
				return nil, nil, false, false, formatErr("bitstream", "unexpected end of bitstream")
			}
			partialTrunc = true
		} else {
			if _, err := br.readBytesAligned(int(toc.totalLen)); err != nil {
				return nil, nil, false, false, err
			}
		}
		isVis := fh.normalFrame && (opts.Uncoalesced || fh.duration > 0 || fh.isLast || (partialTrunc && completeVis == 0))
		if isVis {
			completeVis++
		}
		if fh.isLast || partialTrunc {
			reachedLast = true
			break
		}
	}
	if targetIdx >= completeVis {
		if reachedLast {
			info := dec.Info()
			return nil, &info, false, true, nil
		}
		return nil, nil, false, false, nil
	}
	decOpts := opts
	if !eof {
		decOpts.AllowPartialFiles = false
	}
	dec.opts = decOpts
	fr, err := dec.DecodeFrame(ctx, targetIdx)
	if err != nil {
		return nil, nil, false, false, err
	}
	info := dec.Info()
	hasMore := targetIdx+1 < completeVis
	doneNow := reachedLast && targetIdx+1 >= completeVis
	return fr, &info, hasMore, doneNow, nil
}

// isCompleteBareCodestream 检查当前裸码流缓冲是否已完整包含至末帧TOC载荷结束
// 入参: data 裸码流字节切片, opts 解码选项
// 返回: bool 裸码流是否完整无截断
func isCompleteBareCodestream(data []byte, opts DecodeOptions) bool {
	br := newBitReader(data)
	hdr, err := readCodestreamHeader(br, opts.Limits)
	if err != nil || br.zeroPadToByte() != nil {
		return false
	}
	if hdr.havePreview {
		trunc, err := skipPreviewFrame(br, hdr, opts)
		if err != nil || trunc {
			return false
		}
	}
	for {
		fh, err := readFrameHeader(br, hdr, false)
		if err != nil {
			return false
		}
		_, _, numSections, err := checkFrameLimits(opts.Limits, hdr, fh)
		if err != nil {
			return false
		}
		toc, err := readFrameTOCEx(br, numSections, false)
		if err != nil {
			return false
		}
		avail := len(br.data) - br.byteOffset()
		if uint64(avail) < toc.totalLen {
			return false
		}
		if _, err := br.readBytesAligned(int(toc.totalLen)); err != nil {
			return false
		}
		if fh.isLast {
			return true
		}
	}
}

// hasProgressivePayload 检查当前可用帧区字节是否已具备完整首帧帧头、TOC及非空有效载荷
// 入参: frameData 码流头之后的帧区字节切片, hdr 码流头配置, opts 解码选项
// 返回: bool 是否具备可渲染的渐进载荷数据
func hasProgressivePayload(frameData []byte, hdr *codestreamHeader, opts DecodeOptions) bool {
	if len(frameData) == 0 {
		return false
	}
	br := newBitReader(frameData)
	if hdr.havePreview {
		trunc, err := skipPreviewFrame(br, hdr, opts)
		if err != nil || trunc {
			return false
		}
	}
	fh, err := readFrameHeader(br, hdr, false)
	if err != nil {
		return false
	}
	_, _, numSections, err := checkFrameLimits(opts.Limits, hdr, fh)
	if err != nil {
		return false
	}
	toc, err := readFrameTOCEx(br, numSections, true)
	if err != nil {
		return false
	}
	avail := len(br.data) - br.byteOffset()
	if avail <= 0 {
		return false
	}
	if len(toc.sizes) == 1 {
		return uint64(avail) >= toc.totalLen
	}
	return uint64(avail) >= toc.offsets[0]+uint64(toc.sizes[0])
}

// initHeader 根据首帧已预处理光栅与动画元信息初始化StreamEncoder的码流头、输出模式与预览帧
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
	se.useModular = shouldUseModular(r, se.opts)
	se.useXYB = shouldUseXYB(r, se.opts, se.useModular)
	hdr := buildCodestreamHeaderFromRaster(r, se.opts, se.useXYB)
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
	if (firstMod && resolveGroupSizeShift(fo) > 1) || fo.ProgressiveDC > 2 {
		se.exceedsLevel5 = true
		if se.opts.Level == 5 {
			return formatErr("encoder", "codestream frame options exceed Level 5 limits")
		}
		if se.opts.Level == 0 && level == 5 {
			level = 10
		}
	}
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
		level != 5
	se.streamContainer = se.needContainer && !(se.opts.IncludeIndex && hdr.haveAnimation)
	if se.streamContainer {
		prefix, err := buildStreamContainerPrefix(level, se.opts)
		if err != nil {
			return err
		}
		if _, err := se.w.Write(prefix); err != nil {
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

// flushPending 将当前单帧前瞻缓冲中的待定帧编码为字节块写出并释放其像素内存
// 入参: ctx 取消与超时控制Context, isLast 当前帧是否为动画末帧
// 返回: error 编码或写入错误
func (se *StreamEncoder) flushPending(ctx context.Context, isLast bool) error {
	p := se.pending
	se.pending = nil
	frameOffset := se.writtenBytes
	fo := mergeFrameEncodeOptions(se.opts, p.frame.Options)
	frameUseModular := resolveFrameUseModular(p.raster, fo, se.hdr, se.useModular)
	if (frameUseModular && resolveGroupSizeShift(fo) > 1) || fo.ProgressiveDC > 2 {
		se.exceedsLevel5 = true
		if se.opts.Level == 5 {
			return formatErr("encoder", "codestream frame options exceed Level 5 limits")
		}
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
	var sections [][]byte
	if frameUseModular {
		chans, mcfg := buildModularChannelsAndConfig(p.raster, se.hdr, fh, fo)
		sections, err = encodeModularFrameSections(ctx, chans, mcfg, fh, se.hdr, feat, fo.Workers)
	} else {
		sections, _, err = encodeVarDCTFrameData(ctx, p.raster, se.hdr, fh, fo, feat)
	}
	if err != nil {
		return err
	}
	if err := writeFrameWithSections(fbw, fh, se.hdr, sections, fo.CenterFirst, fo.CenterPoint); err != nil {
		return err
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

// writeRawChunk 按输出模式将已字节对齐的码流片段追加到容器缓冲、封装为流式jxlp盒或直写目标写入器
// 入参: chunk 已对齐的码流字节片段, isLast 当前片段是否为整个码流的最后一个jxlp分片
// 返回: error 底层写入错误
func (se *StreamEncoder) writeRawChunk(chunk []byte, isLast bool) error {
	if len(chunk) == 0 && !(se.streamContainer && isLast) {
		return nil
	}
	if se.streamContainer {
		partSz := se.opts.PartialCodestreamSize
		if partSz <= 0 {
			partSz = len(chunk)
		}
		for pos := 0; pos < len(chunk) || (len(chunk) == 0 && pos == 0); {
			end := min(pos+partSz, len(chunk))
			sub := chunk[pos:end]
			pos = end
			idx := se.jxlpIdx
			if isLast && pos >= len(chunk) {
				idx |= 0x80000000
			}
			se.jxlpIdx++
			payload := make([]byte, 4+len(sub))
			binary.BigEndian.PutUint32(payload[:4], idx)
			copy(payload[4:], sub)
			box := appendBox(nil, [4]byte{'j', 'x', 'l', 'p'}, payload)
			if _, err := se.w.Write(box); err != nil {
				return err
			}
			if len(chunk) == 0 {
				break
			}
		}
	} else if se.needContainer {
		if err := checkLimitsMemory(se.opts.Limits, uint64(se.csBuf.Len())+uint64(len(chunk)), "stream encoder codestream buffer"); err != nil {
			return err
		}
		se.csBuf.Write(chunk)
	} else {
		if _, err := se.w.Write(chunk); err != nil {
			return err
		}
	}
	se.writtenBytes += uint64(len(chunk))
	return nil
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
