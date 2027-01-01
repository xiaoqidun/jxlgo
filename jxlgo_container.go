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
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"io"
	"math"
	"math/bits"
	"strings"

	"github.com/andybalholm/brotli"
)

// jxlCodestreamSig、jxlContainerSig与jxlFtypBox保存JXL裸码流签名、ISOBMFF容器签名及固定ftyp盒字节
var (
	jxlCodestreamSig = []byte{0xff, 0x0a}
	jxlContainerSig  = []byte{0x00, 0x00, 0x00, 0x0c, 'J', 'X', 'L', ' ', 0x0d, 0x0a, 0x87, 0x0a}
	jxlFtypBox       = []byte{0x00, 0x00, 0x00, 0x14, 'f', 't', 'y', 'p', 'j', 'x', 'l', ' ', 0x00, 0x00, 0x00, 0x00, 'j', 'x', 'l', ' '}
)

// Container 表示可无损编辑与重组的ISOBMFF JXL容器结构
// Level指定容器档次（0或默认5省略jxll盒，显式读入的5或10保留写入jxll盒），MinorVersion为ftyp次版本号，Boxes按顺序保存除签名、ftyp与jxll外的全部顶层盒
type Container struct {
	Level        uint8
	MinorVersion uint32
	Boxes        []Box
	compatBrands [][4]byte
	explicitJxll bool
	rawBrobs     []containerRawBrob
}

// containerRawBrob 保存从原始容器读取的brob压缩盒载荷及明文摘要以支持未修改时的字节级无损透传
type containerRawBrob struct {
	boxType    [4]byte
	rawPayload []byte
	plainLen   int
	plainSHA   [32]byte
}

// parsedContainer 保存解析后的JXL容器或裸码流元数据、原始盒列表与拼接后的主码流
type parsedContainer struct {
	format         Format
	level          uint8
	minorVersion   uint32
	compatBrands   [][4]byte
	hasJxll        bool
	codestream     []byte
	jbrd           []byte
	exif           []byte
	exifs          [][]byte
	exifOffsets    []uint32
	exifTIFFOffset uint32
	xml            [][]byte
	jumbf          [][]byte
	frameIndex     *FrameIndex
	gainMap        *GainMap
	boxes          []Box
	boxOffsets     []int64
	rawBrobs       [][]byte
	source         *codestreamSource
}

// csSegment 描述稀疏码流在底层io.ReaderAt中的单段物理字节区间映射
type csSegment struct {
	csOff   int64
	physOff int64
	length  int64
}

// codestreamSource 抽象只读内存切片或基于io.ReaderAt分段映射的JXL码流按需随机访问源
type codestreamSource struct {
	data  []byte
	ra    io.ReaderAt
	segs  []csSegment
	total int64
}

// Sniff 根据前导魔数字节快速识别数据属于JXL裸码流、ISOBMFF容器或未知格式
// 入参: data 待检测的字节切片（至少前2字节识别裸码流，前12字节识别容器）
// 返回: Format 识别出的封装格式
func Sniff(data []byte) Format {
	return detectFormat(data)
}

// DecodeInfo 流式仅读取最小头部与容器元数据盒并解析Info（非io.ReadSeeker输入不读取码流盒之后的尾随元数据盒），不触发整图像素解码
// 入参: ctx 用于取消控制的Context, r 输入字节流读取器, opts 可选解码选项
// 返回: Info 解析得到的图像与容器元信息, error 读取、取消、超限或格式错误
func DecodeInfo(ctx context.Context, r io.Reader, opts *DecodeOptions) (Info, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return Info{}, err
	}
	if r == nil {
		return Info{}, formatErr("decoder", "nil reader")
	}
	var o DecodeOptions
	if opts != nil {
		o = *opts
	}
	if err := validateDecodeOptions(o); err != nil {
		return Info{}, err
	}
	hdr, pc, err := readInfoStreaming(ctx, r, o)
	if err != nil {
		return Info{}, err
	}
	if o.StrictLevel {
		if err := validateStrictCodestreamLevel(hdr, pc.level); err != nil {
			return Info{}, err
		}
	}
	return infoFromHeaderAndContainer(hdr, pc, o), nil
}

// DecodeInfoBytes 从只读内存字节切片零拷贝解析图像与容器元信息，不触发整图像素解码
// 入参: ctx 用于取消控制的Context, data 完整JXL容器或裸码流字节切片, opts 可选解码选项
// 返回: Info 解析得到的图像与容器元信息, error 取消、超限或格式错误
func DecodeInfoBytes(ctx context.Context, data []byte, opts *DecodeOptions) (Info, error) {
	dec, err := NewDecoderBytes(ctx, data, opts)
	if err != nil {
		return Info{}, err
	}
	defer dec.Close()
	return dec.Info(), nil
}

// CanReconstructJPEG 检测输入JXL容器是否携带可无损还原原始JPEG的jbrd重建盒，不触发整图像素解码、码流头解析与主码流内存分配
// 入参: ctx 用于取消控制的Context, r 输入字节流读取器, limits 资源上限配置
// 返回: bool 是否包含jbrd无损重建盒, error 取消、超限、读取或格式错误
func CanReconstructJPEG(ctx context.Context, r io.Reader, limits Limits) (bool, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return false, err
	}
	if r == nil {
		return false, formatErr("container", "nil reader")
	}
	limits = normalizeLimits(limits)
	rs, canSeek := r.(io.ReadSeeker)
	var totalRead uint64
	readExact := func(buf []byte) (int, error) {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		n, err := io.ReadFull(r, buf)
		totalRead += uint64(n)
		if limErr := checkLimitsInput(limits, totalRead); limErr != nil {
			return n, limErr
		}
		return n, err
	}
	var sig [12]byte
	nSig, err := readExact(sig[:])
	if err != nil && err != io.EOF && err != io.ErrUnexpectedEOF {
		return false, err
	}
	head := sig[:nSig]
	if len(head) >= 2 && bytes.Equal(head[:2], jxlCodestreamSig) {
		return false, nil
	}
	if len(head) < len(jxlContainerSig) || !bytes.Equal(head, jxlContainerSig) {
		return false, formatErr("container", "unrecognized JXL signature")
	}
	boxIdx := 1
	var discardBuf [32768]byte
	for {
		if err := ctx.Err(); err != nil {
			return false, err
		}
		var bh [8]byte
		_, herr := readExact(bh[:])
		if herr == io.EOF {
			return false, nil
		}
		if herr != nil {
			if herr == io.ErrUnexpectedEOF {
				return false, formatErr("container", "truncated box header")
			}
			return false, herr
		}
		rawSize := binary.BigEndian.Uint32(bh[:4])
		var boxType [4]byte
		copy(boxType[:], bh[4:8])
		unbounded := false
		var payloadLen uint64
		switch rawSize {
		case 0:
			unbounded = true
		case 1:
			var eb [8]byte
			if _, eerr := readExact(eb[:]); eerr != nil {
				if eerr == io.EOF || eerr == io.ErrUnexpectedEOF {
					return false, formatErr("container", "truncated extended box size")
				}
				return false, eerr
			}
			extSize := binary.BigEndian.Uint64(eb[:])
			if extSize < 16 {
				return false, formatErr("container", "invalid extended box size")
			}
			payloadLen = extSize - 16
		default:
			if rawSize < 8 {
				return false, formatErr("container", "invalid box size")
			}
			payloadLen = uint64(rawSize - 8)
		}
		if boxIdx == 1 && boxType != [4]byte{'f', 't', 'y', 'p'} {
			return false, formatErr("container", "second box must be ftyp")
		}
		verifyNonEmptyJBRD := func(rem uint64, isUnbounded bool) (bool, error) {
			if !isUnbounded {
				if rem == 0 {
					return false, nil
				}
				if limitActive(limits.MaxInputBytes) && rem > limits.MaxInputBytes-totalRead {
					req, carry := bits.Add64(totalRead, rem, 0)
					if carry != 0 {
						req = math.MaxUint64
					}
					return false, limitErr("input", limits.MaxInputBytes, req, "input size exceeds limit")
				}
				if canSeek && rem <= math.MaxInt64 {
					curPos, s1 := rs.Seek(0, io.SeekCurrent)
					endPos, s2 := rs.Seek(0, io.SeekEnd)
					if s1 == nil && curPos >= 0 {
						_, _ = rs.Seek(curPos, io.SeekStart)
					}
					if s1 == nil && s2 == nil && curPos >= 0 && endPos >= curPos {
						if rem > uint64(endPos-curPos) {
							return false, formatErr("container", "box extends past end of file")
						}
						return true, nil
					}
				}
				var probe [1]byte
				if _, perr := readExact(probe[:]); perr != nil {
					if perr == io.EOF || perr == io.ErrUnexpectedEOF {
						return false, formatErr("container", "box extends past end of file")
					}
					return false, perr
				}
				return true, nil
			}
			var probe [1]byte
			if _, perr := readExact(probe[:]); perr != nil {
				if perr == io.EOF {
					return false, nil
				}
				return false, perr
			}
			return true, nil
		}
		if boxType == [4]byte{'j', 'b', 'r', 'd'} {
			return verifyNonEmptyJBRD(payloadLen, unbounded)
		}
		if boxType == [4]byte{'b', 'r', 'o', 'b'} {
			if !unbounded && payloadLen < 4 {
				return false, formatErr("container", "truncated brob box")
			}
			var inner [4]byte
			if _, berr := readExact(inner[:]); berr != nil {
				if berr == io.EOF || berr == io.ErrUnexpectedEOF {
					return false, formatErr("container", "truncated brob box")
				}
				return false, berr
			}
			if !unbounded {
				payloadLen -= 4
			}
			if inner == [4]byte{'j', 'b', 'r', 'd'} {
				return verifyNonEmptyJBRD(payloadLen, unbounded)
			}
		}
		if unbounded {
			return false, nil
		}
		if limitActive(limits.MaxInputBytes) && payloadLen > limits.MaxInputBytes-totalRead {
			req, carry := bits.Add64(totalRead, payloadLen, 0)
			if carry != 0 {
				req = math.MaxUint64
			}
			return false, limitErr("input", limits.MaxInputBytes, req, "input size exceeds limit")
		}
		if canSeek && payloadLen > 0 && payloadLen <= math.MaxInt64 {
			curPos, s1 := rs.Seek(0, io.SeekCurrent)
			endPos, s2 := rs.Seek(0, io.SeekEnd)
			if s1 == nil && s2 == nil && curPos >= 0 && endPos >= curPos {
				if payloadLen > uint64(endPos-curPos) {
					_, _ = rs.Seek(curPos, io.SeekStart)
					return false, formatErr("container", "box extends past end of file")
				}
				if _, s3 := rs.Seek(curPos+int64(payloadLen), io.SeekStart); s3 != nil {
					return false, s3
				}
				totalRead += payloadLen
				boxIdx++
				continue
			}
			if s1 == nil && curPos >= 0 {
				_, _ = rs.Seek(curPos, io.SeekStart)
			}
		}
		for rem := payloadLen; rem > 0; {
			if cerr := ctx.Err(); cerr != nil {
				return false, cerr
			}
			want := len(discardBuf)
			if rem < uint64(want) {
				want = int(rem)
			}
			nr, serr := r.Read(discardBuf[:want])
			if nr > 0 {
				totalRead += uint64(nr)
				rem -= uint64(nr)
			}
			if serr == io.EOF {
				if rem > 0 {
					return false, formatErr("container", "box extends past end of file")
				}
				break
			}
			if serr != nil {
				return false, serr
			}
		}
		boxIdx++
	}
}

// ReadContainer 从r读取JXL容器或裸码流并构造可无损编辑的Container结构
// 入参: ctx 用于取消控制的Context, r 输入字节流读取器, limits 资源上限配置
// 返回: *Container 解析后的容器对象, error 取消、读取、超限或容器结构错误
func ReadContainer(ctx context.Context, r io.Reader, limits Limits) (*Container, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if r == nil {
		return nil, formatErr("container", "nil reader")
	}
	lim := normalizeLimits(limits)
	data, err := readAllWithLimits(ctx, r, lim)
	if err != nil {
		return nil, err
	}
	pc, err := parseContainerOrCodestreamCtx(ctx, data, lim, false)
	if err != nil {
		return nil, err
	}
	if pc.format == FormatCodestream {
		return &Container{
			Level: 0,
			Boxes: []Box{{
				Type: [4]byte{'j', 'x', 'l', 'c'},
				Data: append([]byte(nil), pc.codestream...),
			}},
		}, nil
	}
	boxes := make([]Box, 0, len(pc.boxes))
	rawBrobs := make([]containerRawBrob, 0, len(pc.boxes))
	for i, b := range pc.boxes {
		if b.Type == [4]byte{'j', 'x', 'l', 'l'} {
			continue
		}
		plainCopy := append([]byte(nil), b.Data...)
		boxes = append(boxes, Box{
			Type:       b.Type,
			Compressed: b.Compressed,
			Data:       plainCopy,
		})
		var rb containerRawBrob
		if b.Compressed && i < len(pc.rawBrobs) && len(pc.rawBrobs[i]) > 0 {
			rb = containerRawBrob{
				boxType:    b.Type,
				rawPayload: append([]byte(nil), pc.rawBrobs[i]...),
				plainLen:   len(plainCopy),
				plainSHA:   sha256.Sum256(plainCopy),
			}
		}
		rawBrobs = append(rawBrobs, rb)
	}
	return &Container{
		Level:        pc.level,
		MinorVersion: pc.minorVersion,
		Boxes:        boxes,
		compatBrands: append([][4]byte(nil), pc.compatBrands...),
		explicitJxll: pc.hasJxll,
		rawBrobs:     rawBrobs,
	}, nil
}

// WrapCodestream 将JXL裸码流与附加容器盒无损封装为ISOBMFF JXL容器并写入w
// 入参: w 输出写入器, codestream 完整JXL裸码流字节, boxes 可选附加顶层盒列表, partialSize 大于0时按该分片大小切分为jxlp盒
// 返回: error 码流签名非法、盒型冲突、压缩或写入错误
func WrapCodestream(w io.Writer, codestream []byte, boxes []Box, partialSize int) error {
	if w == nil {
		return formatErr("container", "nil writer")
	}
	if partialSize < 0 {
		return formatErr("container", "negative partial codestream size")
	}
	if detectFormat(codestream) != FormatCodestream {
		return formatErr("container", "input is not a bare JXL codestream")
	}
	reqLevel := uint8(0)
	explicitJxll := false
	var seenJxli, seenJhgm, seenJbrd bool
	var preBoxes []Box
	var postBoxes []Box
	for _, b := range boxes {
		if b.Type == [4]byte{'j', 'x', 'l', 'l'} {
			if b.Compressed || explicitJxll || len(b.Data) != 1 || (b.Data[0] != 5 && b.Data[0] != 10) {
				return formatErr("container", "invalid jxll box")
			}
			reqLevel = b.Data[0]
			explicitJxll = true
			continue
		}
		if b.Type == [4]byte{'J', 'X', 'L', ' '} || b.Type == [4]byte{'f', 't', 'y', 'p'} ||
			b.Type == [4]byte{'j', 'x', 'l', 'c'} || b.Type == [4]byte{'j', 'x', 'l', 'p'} ||
			b.Type == [4]byte{'b', 'r', 'o', 'b'} {
			return formatErr("container", "reserved box type not allowed in WrapCodestream")
		}
		switch b.Type {
		case [4]byte{'E', 'x', 'i', 'f'}:
			if len(b.Data) < 4 || uint64(binary.BigEndian.Uint32(b.Data[:4])) > uint64(len(b.Data)-4) {
				return formatErr("container", "invalid Exif box payload or tiff_header_offset")
			}
		case [4]byte{'j', 'x', 'l', 'i'}:
			if seenJxli {
				return formatErr("container", "duplicate jxli box")
			}
			seenJxli = true
		case [4]byte{'j', 'h', 'g', 'm'}:
			if seenJhgm {
				return formatErr("container", "duplicate jhgm box")
			}
			seenJhgm = true
		case [4]byte{'j', 'b', 'r', 'd'}:
			if seenJbrd {
				return formatErr("container", "duplicate jbrd box")
			}
			seenJbrd = true
		}
		if b.Type == [4]byte{'j', 'x', 'l', 'i'} || b.Type == [4]byte{'j', 'b', 'r', 'd'} {
			preBoxes = append(preBoxes, b)
		} else {
			postBoxes = append(postBoxes, b)
		}
	}
	level, err := resolveCodestreamLevelFull(codestream, reqLevel)
	if err != nil {
		return err
	}
	out := make([]byte, 0, len(codestream)+128)
	out = append(out, jxlContainerSig...)
	out = append(out, jxlFtypBox...)
	if level == 10 || explicitJxll {
		out = appendBox(out, [4]byte{'j', 'x', 'l', 'l'}, []byte{level})
	}
	for _, b := range preBoxes {
		var err error
		out, err = appendMaybeCompressedBox(out, b.Type, b.Data, b.Compressed, 0)
		if err != nil {
			return err
		}
	}
	if partialSize > 0 {
		var idx uint32
		for pos := 0; pos < len(codestream); {
			if idx > 0x7fffffff {
				return formatErr("container", "jxlp index overflow")
			}
			end := min(pos+partialSize, len(codestream))
			chunk := codestream[pos:end]
			pos = end
			rawIdx := idx
			if pos >= len(codestream) {
				rawIdx |= 0x80000000
			} else if idx == 0x7fffffff {
				return formatErr("container", "jxlp index overflow")
			}
			payload := make([]byte, 4+len(chunk))
			binary.BigEndian.PutUint32(payload[:4], rawIdx)
			copy(payload[4:], chunk)
			out = appendBox(out, [4]byte{'j', 'x', 'l', 'p'}, payload)
			idx++
		}
	} else {
		out = appendBox(out, [4]byte{'j', 'x', 'l', 'c'}, codestream)
	}
	for _, b := range postBoxes {
		var err error
		out, err = appendMaybeCompressedBox(out, b.Type, b.Data, b.Compressed, 0)
		if err != nil {
			return err
		}
	}
	_, err = w.Write(out)
	return err
}

// UnwrapCodestream 从JXL容器或裸码流中无损提取纯JXL裸码流字节，不触发像素解码
// 入参: ctx 用于取消控制的Context, r 输入字节流读取器, limits 资源上限配置
// 返回: []byte 提取出的JXL裸码流副本, error 取消、读取、超限或格式错误
func UnwrapCodestream(ctx context.Context, r io.Reader, limits Limits) ([]byte, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if r == nil {
		return nil, formatErr("container", "nil reader")
	}
	lim := normalizeLimits(limits)
	data, err := readAllWithLimits(ctx, r, lim)
	if err != nil {
		return nil, err
	}
	pc, err := parseContainerOrCodestreamCtx(ctx, data, lim, false)
	if err != nil {
		return nil, err
	}
	return append([]byte(nil), pc.codestream...), nil
}

// detectFormat 根据起始魔数识别输入为JXL容器、裸码流或未知格式
// 入参: data 待检测的原始字节数据
// 返回: Format 识别出的封装格式
func detectFormat(data []byte) Format {
	if len(data) >= len(jxlContainerSig) && bytes.Equal(data[:len(jxlContainerSig)], jxlContainerSig) {
		return FormatContainer
	}
	if len(data) >= len(jxlCodestreamSig) && bytes.Equal(data[:len(jxlCodestreamSig)], jxlCodestreamSig) {
		return FormatCodestream
	}
	return FormatUnknown
}

// parseContainerOrCodestream 校验输入上限并解析JXL裸码流或ISOBMFF容器，支持截断文件容错
// 入参: data 原始输入字节数据, limits 资源上限配置, allowPartial 是否允许截断或不完整容器
// 返回: *parsedContainer 解析结果, error 超限或签名与结构非法时返回错误
func parseContainerOrCodestream(data []byte, limits Limits, allowPartial bool) (*parsedContainer, error) {
	return parseContainerOrCodestreamCtx(context.Background(), data, limits, allowPartial)
}

// parseContainerOrCodestreamCtx 在上下文取消与资源限制下校验输入上限并解析JXL裸码流或ISOBMFF容器
// 入参: ctx 用于取消控制的上下文, data 原始输入字节数据, limits 资源上限配置, allowPartial 是否允许截断或不完整容器
// 返回: *parsedContainer 解析结果, error 取消、超限或签名与结构非法时返回错误
func parseContainerOrCodestreamCtx(ctx context.Context, data []byte, limits Limits, allowPartial bool) (*parsedContainer, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := checkLimitsInput(limits, uint64(len(data))); err != nil {
		return nil, err
	}
	format := detectFormat(data)
	switch format {
	case FormatCodestream:
		return &parsedContainer{
			format:     FormatCodestream,
			level:      5,
			codestream: data,
			source:     newMemoryCodestreamSource(data),
		}, nil
	case FormatContainer:
		return parseContainerCtx(ctx, data, limits, allowPartial)
	default:
		return nil, formatErr("container", "unrecognized JXL signature")
	}
}

// parseContainerCtx 在上下文取消与资源限制下解析ISOBMFF JXL容器中的全部顶层盒、brob压缩盒及jxlc/jxlp码流载荷
// 入参: ctx 用于取消控制的上下文, data 容器原始字节数据, limits 资源上限配置, allowPartial 是否允许截断或不完整容器
// 返回: *parsedContainer 容器解析结果, error 取消、盒结构非法、重复或内存超限时返回错误
func parseContainerCtx(ctx context.Context, data []byte, limits Limits, allowPartial bool) (*parsedContainer, error) {
	return parseContainerInternalCtx(ctx, data, limits, allowPartial, false)
}

// parseContainerInternal 按嵌套策略解析ISOBMFF JXL容器中的全部顶层盒、brob压缩盒及jxlc/jxlp码流载荷
// 入参: data 容器原始字节数据, limits 资源上限配置, allowPartial 是否允许截断或不完整容器, forbidGainMap 是否禁止容器内再次出现jhgm增益图盒
// 返回: *parsedContainer 容器解析结果, error 盒结构非法、重复、违规嵌套或内存超限时返回错误
func parseContainerInternal(data []byte, limits Limits, allowPartial, forbidGainMap bool) (*parsedContainer, error) {
	return parseContainerInternalCtx(context.Background(), data, limits, allowPartial, forbidGainMap)
}

// parseContainerInternalCtx 在上下文取消与嵌套策略约束下解析ISOBMFF JXL容器中的全部顶层盒、brob压缩盒及jxlc/jxlp码流载荷
// 入参: ctx 用于取消控制的上下文, data 容器原始字节数据, limits 资源上限配置, allowPartial 是否允许截断或不完整容器, forbidGainMap 是否禁止容器内再次出现jhgm增益图盒
// 返回: *parsedContainer 容器解析结果, error 取消、盒结构非法、重复、违规嵌套或内存超限时返回错误
func parseContainerInternalCtx(ctx context.Context, data []byte, limits Limits, allowPartial, forbidGainMap bool) (*parsedContainer, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	limits = normalizeLimits(limits)
	if len(data) < len(jxlContainerSig)+len(jxlFtypBox) {
		return nil, formatErr("container", "truncated JXL container")
	}
	res := &parsedContainer{
		format: FormatContainer,
		level:  5,
	}
	pos := len(jxlContainerSig)
	boxIdx := 1
	var hasJxlc bool
	var hasJxlp bool
	var jxlpEnded bool
	var expectedJxlpIdx uint32
	var jxlpBuf bytes.Buffer
	var jxlpParts map[uint32][]byte
	var jxlpLastIdx uint32
	var minorVer uint32
	var seenJxli bool
	var seenJhgm bool
	var seenJbrd bool
	var usedMem uint64
	addMem := func(n uint64, detail string) error {
		sum, carry := bits.Add64(usedMem, n, 0)
		if carry != 0 {
			sum = math.MaxUint64
		}
		usedMem = sum
		return checkLimitsMemory(limits, usedMem, detail)
	}
	hasPartialCS := func() bool {
		return hasJxlc || jxlpBuf.Len() > 0 || len(jxlpParts) > 0
	}
	for pos < len(data) {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if pos+8 > len(data) {
			if allowPartial && hasPartialCS() {
				break
			}
			return nil, formatErr("container", "truncated box header")
		}
		rawSize := binary.BigEndian.Uint32(data[pos : pos+4])
		var boxType [4]byte
		copy(boxType[:], data[pos+4:pos+8])
		hdrLen := 8
		var boxSize uint64
		var payloadEnd int
		truncatedBox := false
		switch rawSize {
		case 0:
			payloadEnd = len(data)
		case 1:
			if pos+16 > len(data) {
				if allowPartial && hasPartialCS() {
					truncatedBox = true
					break
				}
				return nil, formatErr("container", "truncated extended box size")
			}
			boxSize = binary.BigEndian.Uint64(data[pos+8 : pos+16])
			if boxSize < 16 {
				return nil, formatErr("container", "invalid extended box size")
			}
			hdrLen = 16
		default:
			if rawSize < 8 {
				return nil, formatErr("container", "invalid box size")
			}
			boxSize = uint64(rawSize)
		}
		if boxSize > 0 {
			if boxSize > uint64(len(data)-pos) {
				if allowPartial && (boxType == [4]byte{'j', 'x', 'l', 'c'} || boxType == [4]byte{'j', 'x', 'l', 'p'}) {
					payloadEnd = len(data)
					truncatedBox = true
				} else if allowPartial && hasPartialCS() {
					truncatedBox = true
				} else {
					return nil, formatErr("container", "box extends past end of file")
				}
			} else {
				payloadEnd = pos + int(boxSize)
			}
		}
		if truncatedBox && payloadEnd == 0 {
			break
		}
		payload := data[pos+hdrLen : payloadEnd]
		if boxIdx == 1 {
			if boxType != [4]byte{'f', 't', 'y', 'p'} || len(payload) < 12 || (len(payload)-8)%4 != 0 || !bytes.Equal(payload[:4], []byte("jxl ")) {
				return nil, formatErr("container", "second box must be ftyp")
			}
			minorVer = binary.BigEndian.Uint32(payload[4:8])
			if minorVer > 1 {
				return nil, unsupportedErr("container", "unsupported ftyp minor version")
			}
			res.minorVersion = minorVer
			hasCompatJXL := false
			var brands [][4]byte
			for off := 8; off < len(payload); off += 4 {
				var br [4]byte
				copy(br[:], payload[off:off+4])
				brands = append(brands, br)
				if br == [4]byte{'j', 'x', 'l', ' '} {
					hasCompatJXL = true
				}
			}
			if !hasCompatJXL {
				return nil, formatErr("container", "ftyp box missing jxl compatible brand")
			}
			res.compatBrands = brands
		} else {
			if boxType == [4]byte{'J', 'X', 'L', ' '} || boxType == [4]byte{'f', 't', 'y', 'p'} {
				return nil, formatErr("container", "duplicate signature or ftyp box")
			}
			effType := boxType
			effData := payload
			compressed := false
			var rawBrob []byte
			if boxType == [4]byte{'b', 'r', 'o', 'b'} {
				if len(payload) < 4 {
					return nil, formatErr("container", "truncated brob box")
				}
				copy(effType[:], payload[:4])
				if isForbiddenBrobType(effType) {
					return nil, formatErr("container", "forbidden payload box type inside brob")
				}
				brobLimits := limits
				if limitActive(limits.MaxMemoryBytes) {
					if usedMem >= limits.MaxMemoryBytes {
						return nil, limitErr("memory", limits.MaxMemoryBytes, satAdd1(usedMem), "container payload exceeds memory limit")
					}
					brobLimits.MaxMemoryBytes = limits.MaxMemoryBytes - usedMem
				}
				dec, err := brotliDecompressCtx(ctx, payload[4:], brobLimits)
				if err != nil {
					return nil, err
				}
				if err := addMem(uint64(len(dec)), "container brob payload exceeds memory limit"); err != nil {
					return nil, err
				}
				effData = dec
				compressed = true
				rawBrob = payload
			}
			res.boxes = append(res.boxes, Box{
				Type:       effType,
				Compressed: compressed,
				Data:       effData,
			})
			res.boxOffsets = append(res.boxOffsets, int64(pos))
			res.rawBrobs = append(res.rawBrobs, rawBrob)
			switch effType {
			case [4]byte{'j', 'x', 'l', 'l'}:
				if boxIdx != 2 || rawSize == 0 || res.hasJxll || hasJxlc || hasJxlp || len(effData) != 1 {
					return nil, formatErr("container", "invalid jxll box")
				}
				if effData[0] != 5 && effData[0] != 10 {
					return nil, unsupportedErr("container", "unsupported jxll level")
				}
				res.hasJxll = true
				res.level = effData[0]
			case [4]byte{'j', 'x', 'l', 'c'}:
				if hasJxlc || hasJxlp {
					return nil, formatErr("container", "duplicate or conflicting jxlc box")
				}
				hasJxlc = true
				res.codestream = effData
			case [4]byte{'j', 'x', 'l', 'p'}:
				if allowPartial && truncatedBox && len(effData) < 4 {
					if jxlpBuf.Len() > 0 || len(jxlpParts) > 0 {
						break
					}
					return nil, formatErr("container", "truncated jxlp box")
				}
				if hasJxlc || len(effData) < 4 {
					return nil, formatErr("container", "invalid jxlp box")
				}
				hasJxlp = true
				idxRaw := binary.BigEndian.Uint32(effData[:4])
				isLast := (idxRaw & 0x80000000) != 0
				idx := idxRaw & 0x7fffffff
				if !isLast && idx == 0x7fffffff {
					return nil, formatErr("container", "jxlp index overflow")
				}
				if rawSize == 0 && !isLast && (minorVer == 0 || !jxlpEnded) && !allowPartial {
					return nil, formatErr("container", "unbounded jxlp box must be terminating")
				}
				if minorVer == 0 {
					if jxlpEnded || idx != expectedJxlpIdx {
						return nil, formatErr("container", "out-of-order jxlp index")
					}
					expectedJxlpIdx++
					if err := addMem(uint64(len(effData)-4), "container jxlp payload exceeds memory limit"); err != nil {
						return nil, err
					}
					jxlpBuf.Write(effData[4:])
					if isLast {
						jxlpEnded = true
					}
				} else {
					if jxlpParts == nil {
						jxlpParts = make(map[uint32][]byte)
					}
					if _, dup := jxlpParts[idx]; dup {
						return nil, formatErr("container", "duplicate jxlp index")
					}
					if isLast {
						if jxlpEnded {
							return nil, formatErr("container", "duplicate terminating jxlp box")
						}
						jxlpEnded = true
						jxlpLastIdx = idx
					}
					if err := addMem(uint64(len(effData)-4), "container jxlp payload exceeds memory limit"); err != nil {
						return nil, err
					}
					jxlpParts[idx] = effData[4:]
				}
			case [4]byte{'E', 'x', 'i', 'f'}:
				if len(effData) < 4 {
					return nil, formatErr("container", "truncated Exif box")
				}
				tiffOff := binary.BigEndian.Uint32(effData[:4])
				if uint64(tiffOff) > uint64(len(effData)-4) {
					return nil, formatErr("container", "Exif tiff_header_offset exceeds payload")
				}
				if len(res.exifs) == 0 {
					res.exifTIFFOffset = tiffOff
					res.exif = effData[4:]
				}
				res.exifs = append(res.exifs, effData[4:])
				res.exifOffsets = append(res.exifOffsets, tiffOff)
			case [4]byte{'x', 'm', 'l', ' '}:
				res.xml = append(res.xml, effData)
			case [4]byte{'j', 'u', 'm', 'b'}:
				res.jumbf = append(res.jumbf, effData)
			case [4]byte{'j', 'x', 'l', 'i'}:
				if seenJxli {
					return nil, formatErr("container", "duplicate jxli box")
				}
				seenJxli = true
				remLim := limits
				if limitActive(limits.MaxMemoryBytes) {
					if usedMem >= limits.MaxMemoryBytes {
						return nil, limitErr("memory", limits.MaxMemoryBytes, satAdd1(usedMem), "jxli frame index exceeds memory limit")
					}
					remLim.MaxMemoryBytes = limits.MaxMemoryBytes - usedMem
				}
				fi, err := parseFrameIndex(effData, remLim)
				if err != nil {
					return nil, err
				}
				if err := addMem(uint64(len(fi.Entries))*24, "jxli frame index exceeds memory limit"); err != nil {
					return nil, err
				}
				res.frameIndex = fi
			case [4]byte{'j', 'h', 'g', 'm'}:
				if forbidGainMap {
					return nil, formatErr("jhgm", "nested jhgm box inside gain map")
				}
				if seenJhgm {
					return nil, formatErr("container", "duplicate jhgm box")
				}
				seenJhgm = true
				remLim := limits
				if limitActive(limits.MaxMemoryBytes) {
					if usedMem >= limits.MaxMemoryBytes {
						return nil, limitErr("memory", limits.MaxMemoryBytes, satAdd1(usedMem), "jhgm gain map exceeds memory limit")
					}
					remLim.MaxMemoryBytes = limits.MaxMemoryBytes - usedMem
				}
				gm, err := parseGainMapCtx(ctx, effData, remLim)
				if err != nil {
					return nil, err
				}
				if err := addMem(uint64(len(gm.AltICC))+uint64(len(gm.Metadata))+uint64(len(gm.Codestream)), "jhgm gain map exceeds memory limit"); err != nil {
					return nil, err
				}
				res.gainMap = gm
			case [4]byte{'j', 'b', 'r', 'd'}:
				if seenJbrd {
					return nil, formatErr("container", "duplicate jbrd box")
				}
				seenJbrd = true
				res.jbrd = effData
			}
		}
		pos = payloadEnd
		boxIdx++
	}
	if hasJxlp {
		if !jxlpEnded && !allowPartial {
			return nil, formatErr("container", "missing terminating jxlp box")
		}
		if minorVer != 0 {
			if jxlpEnded {
				if uint64(jxlpLastIdx)+1 != uint64(len(jxlpParts)) {
					return nil, formatErr("container", "non-contiguous jxlp indices")
				}
				for i := uint32(0); i <= jxlpLastIdx; i++ {
					if i&1023 == 0 {
						if err := ctx.Err(); err != nil {
							return nil, err
						}
					}
					part, ok := jxlpParts[i]
					if !ok {
						return nil, formatErr("container", "missing jxlp index")
					}
					jxlpBuf.Write(part)
				}
			} else {
				for i := uint32(0); ; i++ {
					if i&1023 == 0 {
						if err := ctx.Err(); err != nil {
							return nil, err
						}
					}
					part, ok := jxlpParts[i]
					if !ok {
						break
					}
					jxlpBuf.Write(part)
				}
			}
		}
		res.codestream = jxlpBuf.Bytes()
	}
	if !hasJxlc && !hasJxlp {
		return nil, formatErr("container", "container missing codestream box")
	}
	res.source = newMemoryCodestreamSource(res.codestream)
	return res, nil
}

// readCodestreamHeaderWithLevelBytes 从只读内存字节切片零拷贝轻量解析JXL码流头与容器声明档次，跳过brob解压与EXIF/XMP/ICC等无关盒
// 入参: ctx 取消控制Context, data 完整JXL容器或裸码流字节切片, limits 输入与资源上限配置
// 返回: *codestreamHeader 解析得到的码流头, uint8 容器声明的jxll档次（裸码流或省略时为5）, error 取消、超限或格式错误
func readCodestreamHeaderWithLevelBytes(ctx context.Context, data []byte, limits Limits) (*codestreamHeader, uint8, error) {
	if err := ctx.Err(); err != nil {
		return nil, 0, err
	}
	limits = normalizeLimits(limits)
	shouldStopOnParseErr := func(br *bitReader, perr error) bool {
		if errors.Is(perr, ErrLimit) || errors.Is(perr, ErrUnsupported) || ctx.Err() != nil {
			return true
		}
		if br.overrun > 0 || br.remainingBits() <= 64 || errors.Is(perr, io.EOF) || errors.Is(perr, io.ErrUnexpectedEOF) {
			return false
		}
		var fe *FormatError
		if errors.As(perr, &fe) && fe.Detail == "unexpected end of bitstream" {
			return false
		}
		return true
	}
	parseHeaderAligned := func(br *bitReader) (*codestreamHeader, error) {
		h, perr := readCodestreamHeaderCtx(ctx, br, limits)
		if perr != nil {
			return nil, perr
		}
		if zerr := br.zeroPadToByte(); zerr != nil {
			return nil, zerr
		}
		return h, nil
	}
	n := uint64(len(data))
	if n >= 2 && bytes.Equal(data[:2], jxlCodestreamSig) {
		if err := checkLimitsInput(limits, min(n, 2)); err != nil {
			return nil, 0, err
		}
		viewLen := n
		capped := false
		if limitActive(limits.MaxInputBytes) && viewLen > limits.MaxInputBytes {
			viewLen = limits.MaxInputBytes
			capped = true
		}
		br := newBitReader(data[:viewLen])
		hdr, perr := parseHeaderAligned(br)
		if perr == nil {
			if err := checkLimitsInput(limits, uint64(br.byteOffset())); err != nil {
				return nil, 0, err
			}
			return hdr, 5, nil
		}
		if capped && !shouldStopOnParseErr(br, perr) {
			return nil, 0, limitErr("input", limits.MaxInputBytes, limits.MaxInputBytes+1, "input size exceeds limit")
		}
		return nil, 0, perr
	}
	if n < uint64(len(jxlContainerSig)) || !bytes.Equal(data[:len(jxlContainerSig)], jxlContainerSig) {
		return nil, 0, formatErr("container", "unrecognized JXL signature")
	}
	off := uint64(len(jxlContainerSig))
	if err := checkLimitsInput(limits, off); err != nil {
		return nil, 0, err
	}
	boxIdx := 1
	level := uint8(5)
	var csBuf []byte
	var minorVer uint32
	var hasJxlc bool
	var hasJxlp bool
	var hasJxll bool
	var jxlpEnded bool
	var expectedJxlpIdx uint32
	var jxlpParts map[uint32][]byte
	var jxlpLastIdx uint32
	var jxlpBuffered uint64
	for off < n {
		if cerr := ctx.Err(); cerr != nil {
			return nil, 0, cerr
		}
		if n-off < 8 {
			return nil, 0, formatErr("container", "truncated box header")
		}
		rawSize := binary.BigEndian.Uint32(data[off : off+4])
		var boxType [4]byte
		copy(boxType[:], data[off+4:off+8])
		off += 8
		if err := checkLimitsInput(limits, off); err != nil {
			return nil, 0, err
		}
		unbounded := false
		var payloadLen uint64
		switch rawSize {
		case 0:
			unbounded = true
			payloadLen = n - off
		case 1:
			if n-off < 8 {
				return nil, 0, formatErr("container", "truncated extended box size")
			}
			extSize := binary.BigEndian.Uint64(data[off : off+8])
			off += 8
			if err := checkLimitsInput(limits, off); err != nil {
				return nil, 0, err
			}
			if extSize < 16 {
				return nil, 0, formatErr("container", "invalid extended box size")
			}
			payloadLen = extSize - 16
		default:
			if rawSize < 8 {
				return nil, 0, formatErr("container", "invalid box size")
			}
			payloadLen = uint64(rawSize - 8)
		}
		if boxIdx == 1 {
			if boxType != [4]byte{'f', 't', 'y', 'p'} || unbounded || payloadLen < 12 || (payloadLen-8)%4 != 0 {
				return nil, 0, formatErr("container", "second box must be ftyp")
			}
			if memErr := checkLimitsMemory(limits, payloadLen, "streaming ftyp box"); memErr != nil {
				return nil, 0, memErr
			}
			if payloadLen > 1<<20 {
				return nil, 0, formatErr("container", "ftyp box exceeds maximum size")
			}
			if payloadLen > n-off {
				return nil, 0, formatErr("container", "truncated ftyp box")
			}
			if err := checkLimitsInput(limits, off+payloadLen); err != nil {
				return nil, 0, err
			}
			ftyp := data[off : off+payloadLen]
			if !bytes.Equal(ftyp[:4], []byte("jxl ")) {
				return nil, 0, formatErr("container", "second box must be ftyp")
			}
			minorVer = binary.BigEndian.Uint32(ftyp[4:8])
			if minorVer > 1 {
				return nil, 0, unsupportedErr("container", "unsupported ftyp minor version")
			}
			hasCompat := false
			for foff := 8; foff < len(ftyp); foff += 4 {
				if bytes.Equal(ftyp[foff:foff+4], []byte("jxl ")) {
					hasCompat = true
					break
				}
			}
			if !hasCompat {
				return nil, 0, formatErr("container", "ftyp box missing jxl compatible brand")
			}
			off += payloadLen
			boxIdx++
			continue
		}
		if boxType == [4]byte{'J', 'X', 'L', ' '} || boxType == [4]byte{'f', 't', 'y', 'p'} {
			return nil, 0, formatErr("container", "duplicate signature or ftyp box")
		}
		if boxType == [4]byte{'j', 'x', 'l', 'l'} {
			if boxIdx != 2 || hasJxll || hasJxlc || hasJxlp || unbounded || payloadLen != 1 {
				return nil, 0, formatErr("container", "invalid jxll box")
			}
			if n-off < 1 {
				return nil, 0, formatErr("container", "truncated jxll box")
			}
			if err := checkLimitsInput(limits, off+1); err != nil {
				return nil, 0, err
			}
			lv := data[off]
			if lv != 5 && lv != 10 {
				return nil, 0, unsupportedErr("container", "unsupported jxll level")
			}
			level = lv
			hasJxll = true
			off++
			boxIdx++
			continue
		}
		if boxType == [4]byte{'b', 'r', 'o', 'b'} {
			if !unbounded && payloadLen < 4 {
				return nil, 0, formatErr("container", "truncated brob box")
			}
			if n-off < 4 {
				return nil, 0, formatErr("container", "truncated brob box")
			}
			if err := checkLimitsInput(limits, off+4); err != nil {
				return nil, 0, err
			}
			var innerType [4]byte
			copy(innerType[:], data[off:off+4])
			if isForbiddenBrobType(innerType) {
				return nil, 0, formatErr("container", "forbidden payload box type inside brob")
			}
			if unbounded {
				return nil, 0, formatErr("container", "container missing codestream box")
			}
			off += 4
			payloadLen -= 4
		}
		if boxType == [4]byte{'j', 'x', 'l', 'c'} || boxType == [4]byte{'j', 'x', 'l', 'p'} {
			if boxType == [4]byte{'j', 'x', 'l', 'c'} {
				if hasJxlc || hasJxlp {
					return nil, 0, formatErr("container", "duplicate or conflicting jxlc box")
				}
				hasJxlc = true
				avail := min(payloadLen, n-off)
				viewLen := avail
				capped := false
				if limitActive(limits.MaxInputBytes) && limits.MaxInputBytes-off < viewLen {
					viewLen = limits.MaxInputBytes - off
					capped = true
				}
				br := newBitReader(data[off : off+viewLen])
				hdr, perr := parseHeaderAligned(br)
				if perr == nil {
					if err := checkLimitsInput(limits, off+uint64(br.byteOffset())); err != nil {
						return nil, 0, err
					}
					return hdr, level, nil
				}
				if shouldStopOnParseErr(br, perr) {
					return nil, 0, perr
				}
				if capped {
					return nil, 0, limitErr("input", limits.MaxInputBytes, off+viewLen+1, "input size exceeds limit")
				}
				if !unbounded && payloadLen > n-off {
					return nil, 0, formatErr("container", "box extends past end of file")
				}
				return nil, 0, perr
			}
			if hasJxlc || (!unbounded && payloadLen < 4) {
				return nil, 0, formatErr("container", "invalid jxlp box")
			}
			hasJxlp = true
			if n-off < 4 {
				return nil, 0, formatErr("container", "truncated jxlp index")
			}
			idxRaw := binary.BigEndian.Uint32(data[off : off+4])
			off += 4
			if err := checkLimitsInput(limits, off); err != nil {
				return nil, 0, err
			}
			isLast := (idxRaw & 0x80000000) != 0
			idx := idxRaw & 0x7fffffff
			if !isLast && idx == 0x7fffffff {
				return nil, 0, formatErr("container", "jxlp index overflow")
			}
			if unbounded && !isLast && (minorVer == 0 || !jxlpEnded) {
				return nil, 0, formatErr("container", "unbounded jxlp box must be terminating")
			}
			if !unbounded {
				payloadLen -= 4
			} else {
				payloadLen = n - off
			}
			if minorVer == 0 {
				if jxlpEnded || idx != expectedJxlpIdx {
					return nil, 0, formatErr("container", "out-of-order jxlp index")
				}
				expectedJxlpIdx++
				if isLast {
					jxlpEnded = true
				}
				avail := min(payloadLen, n-off)
				viewLen := avail
				capped := false
				if limitActive(limits.MaxInputBytes) && limits.MaxInputBytes-off < viewLen {
					viewLen = limits.MaxInputBytes - off
					capped = true
				}
				part := data[off : off+viewLen]
				if len(csBuf) == 0 {
					br := newBitReader(part)
					hdr, perr := parseHeaderAligned(br)
					if perr == nil {
						if err := checkLimitsInput(limits, off+uint64(br.byteOffset())); err != nil {
							return nil, 0, err
						}
						return hdr, level, nil
					}
					if shouldStopOnParseErr(br, perr) {
						return nil, 0, perr
					}
					if capped {
						return nil, 0, limitErr("input", limits.MaxInputBytes, off+viewLen+1, "input size exceeds limit")
					}
					if !unbounded && payloadLen > n-off {
						return nil, 0, formatErr("container", "box extends past end of file")
					}
					if jxlpEnded {
						return nil, 0, perr
					}
					if memErr := checkLimitsMemory(limits, uint64(len(part)), "streaming header buffer"); memErr != nil {
						return nil, 0, memErr
					}
					csBuf = append(csBuf, part...)
				} else {
					if memErr := checkLimitsMemory(limits, uint64(len(csBuf))+uint64(len(part)), "streaming header buffer"); memErr != nil {
						return nil, 0, memErr
					}
					csBuf = append(csBuf, part...)
					br := newBitReader(csBuf)
					hdr, perr := parseHeaderAligned(br)
					if perr == nil {
						return hdr, level, nil
					}
					if shouldStopOnParseErr(br, perr) {
						return nil, 0, perr
					}
					if capped {
						return nil, 0, limitErr("input", limits.MaxInputBytes, off+viewLen+1, "input size exceeds limit")
					}
					if !unbounded && payloadLen > n-off {
						return nil, 0, formatErr("container", "box extends past end of file")
					}
					if jxlpEnded {
						return nil, 0, perr
					}
				}
				off += avail
				boxIdx++
				continue
			}
			if jxlpParts == nil {
				jxlpParts = make(map[uint32][]byte)
			}
			if _, dup := jxlpParts[idx]; idx < expectedJxlpIdx || dup {
				return nil, 0, formatErr("container", "duplicate jxlp index")
			}
			if isLast {
				if jxlpEnded {
					return nil, 0, formatErr("container", "duplicate terminating jxlp box")
				}
				jxlpEnded = true
				jxlpLastIdx = idx
			}
			if !unbounded && payloadLen > n-off {
				return nil, 0, formatErr("container", "box extends past end of file")
			}
			if limitActive(limits.MaxInputBytes) && payloadLen > limits.MaxInputBytes-off {
				req, carry := bits.Add64(off, payloadLen, 0)
				if carry != 0 {
					req = math.MaxUint64
				}
				return nil, 0, limitErr("input", limits.MaxInputBytes, req, "input size exceeds limit")
			}
			usedCS, carry := bits.Add64(uint64(len(csBuf)), jxlpBuffered, 0)
			if carry != 0 {
				usedCS = math.MaxUint64
			}
			mapBytes := uint64(len(jxlpParts)+1) * 40
			usedWithMap, cMap := bits.Add64(usedCS, mapBytes, 0)
			if cMap != 0 {
				usedWithMap = math.MaxUint64
			}
			if memErr := checkLimitsMemory(limits, usedWithMap, "streaming jxlp map"); memErr != nil {
				return nil, 0, memErr
			}
			part := data[off : off+payloadLen]
			off += payloadLen
			jxlpParts[idx] = part
			jxlpBuffered += uint64(len(part))
			if len(csBuf) == 0 && expectedJxlpIdx == 0 {
				if p0, ok := jxlpParts[0]; ok {
					br := newBitReader(p0)
					if hdr, perr := parseHeaderAligned(br); perr == nil {
						return hdr, level, nil
					} else if shouldStopOnParseErr(br, perr) {
						return nil, 0, perr
					}
				}
			}
			for {
				nextPart, ok := jxlpParts[expectedJxlpIdx]
				if !ok {
					break
				}
				if memErr := checkLimitsMemory(limits, uint64(len(csBuf))+uint64(len(nextPart)), "streaming header buffer"); memErr != nil {
					return nil, 0, memErr
				}
				csBuf = append(csBuf, nextPart...)
				jxlpBuffered -= uint64(len(nextPart))
				delete(jxlpParts, expectedJxlpIdx)
				expectedJxlpIdx++
			}
			if len(csBuf) > 0 {
				br := newBitReader(csBuf)
				hdr, perr := parseHeaderAligned(br)
				if perr == nil {
					return hdr, level, nil
				}
				if shouldStopOnParseErr(br, perr) {
					return nil, 0, perr
				}
			}
			if jxlpEnded && expectedJxlpIdx == jxlpLastIdx+1 && len(jxlpParts) == 0 {
				br := newBitReader(csBuf)
				hdr, perr := parseHeaderAligned(br)
				return hdr, level, perr
			}
			boxIdx++
			continue
		}
		if unbounded {
			return nil, 0, formatErr("container", "container missing codestream box")
		}
		if payloadLen > math.MaxInt64 {
			return nil, 0, formatErr("container", "box extends past end of file")
		}
		if limitActive(limits.MaxInputBytes) && payloadLen > limits.MaxInputBytes-off {
			req, carry := bits.Add64(off, payloadLen, 0)
			if carry != 0 {
				req = math.MaxUint64
			}
			return nil, 0, limitErr("input", limits.MaxInputBytes, req, "input size exceeds limit")
		}
		if payloadLen > n-off {
			return nil, 0, formatErr("container", "box extends past end of file")
		}
		off += payloadLen
		boxIdx++
	}
	return nil, 0, formatErr("container", "container missing codestream box")
}

// readCodestreamHeaderWithLevelStreaming 仅从流中按需读取最小前缀字节并解析JXL码流头与容器声明档次
// 入参: ctx 取消控制Context, r 输入字节流读取器, limits 输入与资源上限配置
// 返回: *codestreamHeader 解析得到的码流头, uint8 容器声明的jxll档次（裸码流或省略时为5）, error 读取、取消、超限或格式错误
func readCodestreamHeaderWithLevelStreaming(ctx context.Context, r io.Reader, limits Limits) (*codestreamHeader, uint8, error) {
	if r == nil {
		return nil, 0, formatErr("decoder", "nil reader")
	}
	limits = normalizeLimits(limits)
	var totalRead uint64
	readExact := func(buf []byte) (int, error) {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		n, err := io.ReadFull(r, buf)
		totalRead += uint64(n)
		if limErr := checkLimitsInput(limits, totalRead); limErr != nil {
			return n, limErr
		}
		return n, err
	}
	var sig [12]byte
	nSig, err := readExact(sig[:])
	if err != nil && err != io.EOF && err != io.ErrUnexpectedEOF {
		return nil, 0, err
	}
	shouldStopOnParseErr := func(br *bitReader, perr error) bool {
		if errors.Is(perr, ErrLimit) || errors.Is(perr, ErrUnsupported) || ctx.Err() != nil {
			return true
		}
		if br.overrun > 0 || br.remainingBits() <= 64 || errors.Is(perr, io.EOF) || errors.Is(perr, io.ErrUnexpectedEOF) {
			return false
		}
		var fe *FormatError
		if errors.As(perr, &fe) && fe.Detail == "unexpected end of bitstream" {
			return false
		}
		return true
	}
	parseHeaderAligned := func(br *bitReader) (*codestreamHeader, error) {
		h, perr := readCodestreamHeaderCtx(ctx, br, limits)
		if perr != nil {
			return nil, perr
		}
		if zerr := br.zeroPadToByte(); zerr != nil {
			return nil, zerr
		}
		return h, nil
	}
	head := sig[:nSig]
	if len(head) >= 2 && bytes.Equal(head[:2], jxlCodestreamSig) {
		cs := append([]byte(nil), head...)
		chunkSize := 4096
		for {
			if cerr := ctx.Err(); cerr != nil {
				return nil, 0, cerr
			}
			br := newBitReader(cs)
			hdr, perr := parseHeaderAligned(br)
			if perr == nil {
				return hdr, 5, nil
			}
			if err == io.EOF || err == io.ErrUnexpectedEOF || shouldStopOnParseErr(br, perr) {
				return nil, 0, perr
			}
			chunk := make([]byte, chunkSize)
			nr, rerr := r.Read(chunk)
			if nr > 0 {
				totalRead += uint64(nr)
				if limErr := checkLimitsInput(limits, totalRead); limErr != nil {
					return nil, 0, limErr
				}
				if memErr := checkLimitsMemory(limits, uint64(len(cs))+uint64(nr), "streaming header buffer"); memErr != nil {
					return nil, 0, memErr
				}
				cs = append(cs, chunk[:nr]...)
				if chunkSize < 256*1024 {
					chunkSize *= 2
				}
			}
			if rerr == io.EOF {
				err = io.EOF
				if nr == 0 {
					return nil, 0, perr
				}
			} else if rerr != nil {
				return nil, 0, rerr
			}
		}
	}
	if len(head) < len(jxlContainerSig) || !bytes.Equal(head, jxlContainerSig) {
		return nil, 0, formatErr("container", "unrecognized JXL signature")
	}
	boxIdx := 1
	level := uint8(5)
	var csBuf []byte
	var minorVer uint32
	var hasJxlc bool
	var hasJxlp bool
	var hasJxll bool
	var jxlpEnded bool
	var expectedJxlpIdx uint32
	var jxlpParts map[uint32][]byte
	var jxlpLastIdx uint32
	var jxlpBuffered uint64
	chunkSize := 4096
	for {
		if cerr := ctx.Err(); cerr != nil {
			return nil, 0, cerr
		}
		var bh [8]byte
		_, herr := readExact(bh[:])
		if herr == io.EOF {
			return nil, 0, formatErr("container", "container missing codestream box")
		}
		if herr != nil {
			if herr == io.ErrUnexpectedEOF {
				return nil, 0, formatErr("container", "truncated box header")
			}
			return nil, 0, herr
		}
		rawSize := binary.BigEndian.Uint32(bh[:4])
		var boxType [4]byte
		copy(boxType[:], bh[4:8])
		unbounded := false
		var payloadLen uint64
		switch rawSize {
		case 0:
			unbounded = true
		case 1:
			var eb [8]byte
			if _, eerr := readExact(eb[:]); eerr != nil {
				if eerr == io.EOF || eerr == io.ErrUnexpectedEOF {
					return nil, 0, formatErr("container", "truncated extended box size")
				}
				return nil, 0, eerr
			}
			extSize := binary.BigEndian.Uint64(eb[:])
			if extSize < 16 {
				return nil, 0, formatErr("container", "invalid extended box size")
			}
			payloadLen = extSize - 16
		default:
			if rawSize < 8 {
				return nil, 0, formatErr("container", "invalid box size")
			}
			payloadLen = uint64(rawSize - 8)
		}
		if boxIdx == 1 {
			if boxType != [4]byte{'f', 't', 'y', 'p'} || unbounded || payloadLen < 12 || (payloadLen-8)%4 != 0 {
				return nil, 0, formatErr("container", "second box must be ftyp")
			}
			if memErr := checkLimitsMemory(limits, payloadLen, "streaming ftyp box"); memErr != nil {
				return nil, 0, memErr
			}
			if payloadLen > 1<<20 {
				return nil, 0, formatErr("container", "ftyp box exceeds maximum size")
			}
			ftyp := make([]byte, payloadLen)
			if _, ferr := readExact(ftyp); ferr != nil {
				if ferr == io.EOF || ferr == io.ErrUnexpectedEOF {
					return nil, 0, formatErr("container", "truncated ftyp box")
				}
				return nil, 0, ferr
			}
			if !bytes.Equal(ftyp[:4], []byte("jxl ")) {
				return nil, 0, formatErr("container", "second box must be ftyp")
			}
			minorVer = binary.BigEndian.Uint32(ftyp[4:8])
			if minorVer > 1 {
				return nil, 0, unsupportedErr("container", "unsupported ftyp minor version")
			}
			hasCompat := false
			for off := 8; off < len(ftyp); off += 4 {
				if bytes.Equal(ftyp[off:off+4], []byte("jxl ")) {
					hasCompat = true
					break
				}
			}
			if !hasCompat {
				return nil, 0, formatErr("container", "ftyp box missing jxl compatible brand")
			}
			boxIdx++
			continue
		}
		if boxType == [4]byte{'J', 'X', 'L', ' '} || boxType == [4]byte{'f', 't', 'y', 'p'} {
			return nil, 0, formatErr("container", "duplicate signature or ftyp box")
		}
		if boxType == [4]byte{'j', 'x', 'l', 'l'} {
			if boxIdx != 2 || hasJxll || hasJxlc || hasJxlp || unbounded || payloadLen != 1 {
				return nil, 0, formatErr("container", "invalid jxll box")
			}
			var lv [1]byte
			if _, lerr := readExact(lv[:]); lerr != nil {
				if lerr == io.EOF || lerr == io.ErrUnexpectedEOF {
					return nil, 0, formatErr("container", "truncated jxll box")
				}
				return nil, 0, lerr
			}
			if lv[0] != 5 && lv[0] != 10 {
				return nil, 0, unsupportedErr("container", "unsupported jxll level")
			}
			level = lv[0]
			hasJxll = true
			boxIdx++
			continue
		}
		if boxType == [4]byte{'b', 'r', 'o', 'b'} {
			if !unbounded && payloadLen < 4 {
				return nil, 0, formatErr("container", "truncated brob box")
			}
			var innerType [4]byte
			if _, berr := readExact(innerType[:]); berr != nil {
				if berr == io.EOF || berr == io.ErrUnexpectedEOF {
					return nil, 0, formatErr("container", "truncated brob box")
				}
				return nil, 0, berr
			}
			if isForbiddenBrobType(innerType) {
				return nil, 0, formatErr("container", "forbidden payload box type inside brob")
			}
			if unbounded {
				return nil, 0, formatErr("container", "container missing codestream box")
			}
			payloadLen -= 4
		}
		if boxType == [4]byte{'j', 'x', 'l', 'c'} || boxType == [4]byte{'j', 'x', 'l', 'p'} {
			if boxType == [4]byte{'j', 'x', 'l', 'c'} {
				if hasJxlc || hasJxlp {
					return nil, 0, formatErr("container", "duplicate or conflicting jxlc box")
				}
				hasJxlc = true
			} else {
				if hasJxlc || (!unbounded && payloadLen < 4) {
					return nil, 0, formatErr("container", "invalid jxlp box")
				}
				hasJxlp = true
				var idxBytes [4]byte
				if _, ierr := readExact(idxBytes[:]); ierr != nil {
					if ierr == io.EOF || ierr == io.ErrUnexpectedEOF {
						return nil, 0, formatErr("container", "truncated jxlp index")
					}
					return nil, 0, ierr
				}
				idxRaw := binary.BigEndian.Uint32(idxBytes[:])
				isLast := (idxRaw & 0x80000000) != 0
				idx := idxRaw & 0x7fffffff
				if !isLast && idx == 0x7fffffff {
					return nil, 0, formatErr("container", "jxlp index overflow")
				}
				if unbounded && !isLast && (minorVer == 0 || !jxlpEnded) {
					return nil, 0, formatErr("container", "unbounded jxlp box must be terminating")
				}
				if minorVer == 0 {
					if jxlpEnded || idx != expectedJxlpIdx {
						return nil, 0, formatErr("container", "out-of-order jxlp index")
					}
					expectedJxlpIdx++
					if isLast {
						jxlpEnded = true
					}
				} else {
					if jxlpParts == nil {
						jxlpParts = make(map[uint32][]byte)
					}
					if _, dup := jxlpParts[idx]; idx < expectedJxlpIdx || dup {
						return nil, 0, formatErr("container", "duplicate jxlp index")
					}
					if isLast {
						if jxlpEnded {
							return nil, 0, formatErr("container", "duplicate terminating jxlp box")
						}
						jxlpEnded = true
						jxlpLastIdx = idx
					}
					usedCS, carry := bits.Add64(uint64(len(csBuf)), jxlpBuffered, 0)
					if carry != 0 {
						usedCS = math.MaxUint64
					}
					mapBytes := uint64(len(jxlpParts)+1) * 40
					usedWithMap, cMap := bits.Add64(usedCS, mapBytes, 0)
					if cMap != 0 {
						usedWithMap = math.MaxUint64
					}
					if memErr := checkLimitsMemory(limits, usedWithMap, "streaming jxlp map"); memErr != nil {
						return nil, 0, memErr
					}
					var part []byte
					var perr error
					if !unbounded {
						payloadLen -= 4
						part, perr = readBoundedBoxPayload(ctx, r, payloadLen, limits, &totalRead, usedWithMap, "streaming jxlp part")
					} else {
						part, perr = readUnboundedBoxPayload(ctx, r, limits, &totalRead, usedWithMap, "streaming jxlp part")
					}
					if perr != nil {
						return nil, 0, perr
					}
					jxlpParts[idx] = part
					jxlpBuffered += uint64(len(part))
					for {
						nextPart, ok := jxlpParts[expectedJxlpIdx]
						if !ok {
							break
						}
						csBuf = append(csBuf, nextPart...)
						jxlpBuffered -= uint64(len(nextPart))
						delete(jxlpParts, expectedJxlpIdx)
						expectedJxlpIdx++
					}
					if len(csBuf) > 0 {
						br := newBitReader(csBuf)
						hdr, perr := parseHeaderAligned(br)
						if perr == nil {
							return hdr, level, nil
						}
						if shouldStopOnParseErr(br, perr) {
							return nil, 0, perr
						}
					}
					if jxlpEnded && expectedJxlpIdx == jxlpLastIdx+1 && len(jxlpParts) == 0 {
						br := newBitReader(csBuf)
						hdr, perr := parseHeaderAligned(br)
						return hdr, level, perr
					}
					boxIdx++
					continue
				}
				if !unbounded {
					payloadLen -= 4
				}
			}
			rem := payloadLen
			for unbounded || rem > 0 {
				if cerr := ctx.Err(); cerr != nil {
					return nil, 0, cerr
				}
				want := chunkSize
				if !unbounded && uint64(want) > rem {
					want = int(rem)
				}
				chunk := make([]byte, want)
				nr, rerr := r.Read(chunk)
				if nr > 0 {
					totalRead += uint64(nr)
					if limErr := checkLimitsInput(limits, totalRead); limErr != nil {
						return nil, 0, limErr
					}
					if memErr := checkLimitsMemory(limits, uint64(len(csBuf))+uint64(nr), "streaming header buffer"); memErr != nil {
						return nil, 0, memErr
					}
					if !unbounded {
						rem -= uint64(nr)
					}
					csBuf = append(csBuf, chunk[:nr]...)
					br := newBitReader(csBuf)
					hdr, perr := parseHeaderAligned(br)
					if perr == nil {
						return hdr, level, nil
					}
					if shouldStopOnParseErr(br, perr) {
						return nil, 0, perr
					}
					if chunkSize < 256*1024 {
						chunkSize *= 2
					}
				}
				if rerr == io.EOF {
					if !unbounded && rem > 0 {
						return nil, 0, formatErr("container", "box extends past end of file")
					}
					break
				}
				if rerr != nil {
					return nil, 0, rerr
				}
			}
			if hasJxlc || jxlpEnded {
				br := newBitReader(csBuf)
				hdr, perr := parseHeaderAligned(br)
				return hdr, level, perr
			}
			boxIdx++
			continue
		}
		if unbounded {
			return nil, 0, formatErr("container", "container missing codestream box")
		}
		if payloadLen > math.MaxInt64 {
			return nil, 0, formatErr("container", "box extends past end of file")
		}
		if limitActive(limits.MaxInputBytes) && payloadLen > limits.MaxInputBytes-totalRead {
			req, carry := bits.Add64(totalRead, payloadLen, 0)
			if carry != 0 {
				req = math.MaxUint64
			}
			return nil, 0, limitErr("input", limits.MaxInputBytes, req, "input size exceeds limit")
		}
		var discardBuf [32768]byte
		for remSkip := payloadLen; remSkip > 0; {
			if cerr := ctx.Err(); cerr != nil {
				return nil, 0, cerr
			}
			want := len(discardBuf)
			if remSkip < uint64(want) {
				want = int(remSkip)
			}
			nr, serr := r.Read(discardBuf[:want])
			if nr > 0 {
				totalRead += uint64(nr)
				remSkip -= uint64(nr)
			}
			if serr == io.EOF {
				if remSkip > 0 {
					return nil, 0, formatErr("container", "box extends past end of file")
				}
				break
			}
			if serr != nil {
				return nil, 0, serr
			}
		}
		boxIdx++
	}
}

// readInfoStreaming 流式解析JXL裸码流头或容器头及元数据盒，遇io.ReadSeeker时跳过码流主体收集尾随元数据盒
// 入参: ctx 取消控制Context, r 输入字节流读取器, opts 解码选项
// 返回: *codestreamHeader 码流头, *parsedContainer 收集到的容器元数据, error 解析或超限错误
func readInfoStreaming(ctx context.Context, r io.Reader, opts DecodeOptions) (*codestreamHeader, *parsedContainer, error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	limits := normalizeLimits(opts.Limits)
	var totalRead uint64
	readExact := func(buf []byte) (int, error) {
		n, err := io.ReadFull(r, buf)
		totalRead += uint64(n)
		if limErr := checkLimitsInput(limits, totalRead); limErr != nil {
			return n, limErr
		}
		return n, err
	}
	shouldStopOnParseErr := func(br *bitReader, perr error) bool {
		if errors.Is(perr, ErrLimit) || errors.Is(perr, ErrUnsupported) || ctx.Err() != nil {
			return true
		}
		if br.overrun > 0 || br.remainingBits() <= 64 || errors.Is(perr, io.EOF) || errors.Is(perr, io.ErrUnexpectedEOF) {
			return false
		}
		var fe *FormatError
		if errors.As(perr, &fe) && fe.Detail == "unexpected end of bitstream" {
			return false
		}
		return true
	}
	parseHeaderAligned := func(br *bitReader) (*codestreamHeader, error) {
		h, perr := readCodestreamHeaderCtx(ctx, br, limits)
		if perr != nil {
			return nil, perr
		}
		if zerr := br.zeroPadToByte(); zerr != nil {
			return nil, zerr
		}
		return h, nil
	}
	var sig [12]byte
	nSig, err := readExact(sig[:])
	if err != nil && err != io.EOF && err != io.ErrUnexpectedEOF {
		return nil, nil, err
	}
	head := sig[:nSig]
	if len(head) >= 2 && bytes.Equal(head[:2], jxlCodestreamSig) {
		cs := append([]byte(nil), head...)
		chunkSize := 4096
		for {
			if err := ctx.Err(); err != nil {
				return nil, nil, err
			}
			br := newBitReader(cs)
			hdr, perr := parseHeaderAligned(br)
			if perr == nil {
				return hdr, &parsedContainer{format: FormatCodestream, level: 5}, nil
			}
			if err == io.EOF || err == io.ErrUnexpectedEOF || shouldStopOnParseErr(br, perr) {
				return nil, nil, perr
			}
			chunk := make([]byte, chunkSize)
			nr, rerr := r.Read(chunk)
			if nr > 0 {
				totalRead += uint64(nr)
				if limErr := checkLimitsInput(limits, totalRead); limErr != nil {
					return nil, nil, limErr
				}
				if memErr := checkLimitsMemory(limits, uint64(len(cs))+uint64(nr), "streaming header buffer"); memErr != nil {
					return nil, nil, memErr
				}
				cs = append(cs, chunk[:nr]...)
				if chunkSize < 256*1024 {
					chunkSize *= 2
				}
			}
			if rerr == io.EOF {
				err = io.EOF
				if nr == 0 {
					return nil, nil, perr
				}
			} else if rerr != nil {
				return nil, nil, rerr
			}
		}
	}
	if len(head) < len(jxlContainerSig) || !bytes.Equal(head, jxlContainerSig) {
		return nil, nil, formatErr("container", "unrecognized JXL signature")
	}
	seeker, canSeek := r.(io.ReadSeeker)
	var seekEnd int64
	if canSeek {
		curPos, err1 := seeker.Seek(0, io.SeekCurrent)
		endPos, err2 := seeker.Seek(0, io.SeekEnd)
		if err1 != nil || err2 != nil || curPos < 0 || endPos < curPos {
			if err1 == nil && curPos >= 0 {
				_, _ = seeker.Seek(curPos, io.SeekStart)
			}
			canSeek = false
		} else if _, err3 := seeker.Seek(curPos, io.SeekStart); err3 != nil {
			canSeek = false
		} else {
			seekEnd = endPos
		}
	}
	seekSkip := func(rem uint64) error {
		curPos, err := seeker.Seek(0, io.SeekCurrent)
		if err != nil {
			return err
		}
		if curPos < 0 || curPos > seekEnd || rem > uint64(seekEnd-curPos) {
			return formatErr("container", "box extends past end of file")
		}
		nextTotal, carry := bits.Add64(totalRead, rem, 0)
		if carry != 0 {
			nextTotal = math.MaxUint64
		}
		totalRead = nextTotal
		if limErr := checkLimitsInput(limits, totalRead); limErr != nil {
			return limErr
		}
		_, err = seeker.Seek(int64(rem), io.SeekCurrent)
		return err
	}
	pc := &parsedContainer{format: FormatContainer, level: 5}
	var hdr *codestreamHeader
	var csBuf []byte
	var minorVer uint32
	var hasJxlc, hasJxlp, jxlpEnded bool
	var expectedJxlpIdx, jxlpLastIdx uint32
	var jxlpParts map[uint32][]byte
	var jxlpBuffered uint64
	var seenJxli, seenJhgm, seenJbrd bool
	var usedMem uint64
	curTotalMem := func() uint64 {
		s1, c1 := bits.Add64(usedMem, uint64(len(csBuf)), 0)
		s2, c2 := bits.Add64(s1, jxlpBuffered, 0)
		if c1 != 0 || c2 != 0 {
			return math.MaxUint64
		}
		return s2
	}
	addMem := func(n uint64, detail string) error {
		sum, carry := bits.Add64(usedMem, n, 0)
		if carry != 0 {
			sum = math.MaxUint64
		}
		usedMem = sum
		return checkLimitsMemory(limits, curTotalMem(), detail)
	}
	validateInfoEOF := func() error {
		if !hasJxlp || opts.AllowPartialFiles {
			return nil
		}
		if !jxlpEnded {
			return formatErr("container", "missing terminating jxlp box")
		}
		if minorVer != 0 {
			if uint64(expectedJxlpIdx)+uint64(len(jxlpParts)) != uint64(jxlpLastIdx)+1 {
				return formatErr("container", "non-contiguous jxlp indices")
			}
			for i := expectedJxlpIdx; i <= jxlpLastIdx; i++ {
				if _, ok := jxlpParts[i]; !ok {
					return formatErr("container", "missing jxlp index")
				}
			}
		}
		return nil
	}
	recordMetaBox := func(effType [4]byte, effData []byte, compressed bool, boxOff int64) error {
		if err := addMem(40, "streaming metadata box"); err != nil {
			return err
		}
		pc.boxes = append(pc.boxes, Box{Type: effType, Compressed: compressed, Data: effData})
		pc.boxOffsets = append(pc.boxOffsets, boxOff)
		switch effType {
		case [4]byte{'E', 'x', 'i', 'f'}:
			if len(effData) < 4 {
				return formatErr("container", "truncated Exif box")
			}
			tiffOff := binary.BigEndian.Uint32(effData[:4])
			if uint64(tiffOff) > uint64(len(effData)-4) {
				return formatErr("container", "Exif tiff_header_offset exceeds payload")
			}
			if len(pc.exifs) == 0 {
				pc.exifTIFFOffset = tiffOff
				pc.exif = effData[4:]
			}
			pc.exifs = append(pc.exifs, effData[4:])
			pc.exifOffsets = append(pc.exifOffsets, tiffOff)
		case [4]byte{'x', 'm', 'l', ' '}:
			pc.xml = append(pc.xml, effData)
		case [4]byte{'j', 'u', 'm', 'b'}:
			pc.jumbf = append(pc.jumbf, effData)
		case [4]byte{'j', 'x', 'l', 'i'}:
			if seenJxli {
				return formatErr("container", "duplicate jxli box")
			}
			seenJxli = true
			remLim := limits
			if limitActive(limits.MaxMemoryBytes) {
				cur := curTotalMem()
				if cur >= limits.MaxMemoryBytes {
					return limitErr("memory", limits.MaxMemoryBytes, satAdd1(cur), "jxli frame index exceeds memory limit")
				}
				remLim.MaxMemoryBytes = limits.MaxMemoryBytes - cur
			}
			fi, perr := parseFrameIndex(effData, remLim)
			if perr != nil {
				return perr
			}
			if err := addMem(uint64(len(fi.Entries))*24, "jxli frame index exceeds memory limit"); err != nil {
				return err
			}
			pc.frameIndex = fi
		case [4]byte{'j', 'h', 'g', 'm'}:
			if seenJhgm {
				return formatErr("container", "duplicate jhgm box")
			}
			seenJhgm = true
			remLim := limits
			if limitActive(limits.MaxMemoryBytes) {
				cur := curTotalMem()
				if cur >= limits.MaxMemoryBytes {
					return limitErr("memory", limits.MaxMemoryBytes, satAdd1(cur), "jhgm gain map exceeds memory limit")
				}
				remLim.MaxMemoryBytes = limits.MaxMemoryBytes - cur
			}
			gm, perr := parseGainMapCtx(ctx, effData, remLim)
			if perr != nil {
				return perr
			}
			if err := addMem(uint64(len(gm.AltICC))+uint64(len(gm.Metadata))+uint64(len(gm.Codestream)), "jhgm gain map exceeds memory limit"); err != nil {
				return err
			}
			pc.gainMap = gm
		case [4]byte{'j', 'b', 'r', 'd'}:
			if seenJbrd {
				return formatErr("container", "duplicate jbrd box")
			}
			seenJbrd = true
			pc.jbrd = effData
		default:
			if opts.Warning != nil {
				opts.Warning(Diagnostic{Offset: boxOff, Message: "unrecognized container box: " + string(effType[:])})
			}
		}
		return nil
	}
	boxIdx := 1
	chunkSize := 4096
	for {
		if err := ctx.Err(); err != nil {
			return nil, nil, err
		}
		boxOff := int64(totalRead)
		var bh [8]byte
		_, herr := readExact(bh[:])
		if herr == io.EOF {
			if hdr != nil {
				if verr := validateInfoEOF(); verr != nil {
					return nil, nil, verr
				}
				return hdr, pc, nil
			}
			return nil, nil, formatErr("container", "container missing codestream box")
		}
		if herr != nil {
			if herr == io.ErrUnexpectedEOF {
				if hdr != nil && opts.AllowPartialFiles {
					return hdr, pc, nil
				}
				return nil, nil, formatErr("container", "truncated box header")
			}
			return nil, nil, herr
		}
		rawSize := binary.BigEndian.Uint32(bh[:4])
		var boxType [4]byte
		copy(boxType[:], bh[4:8])
		unbounded := false
		var payloadLen uint64
		switch rawSize {
		case 0:
			unbounded = true
		case 1:
			var eb [8]byte
			if _, eerr := readExact(eb[:]); eerr != nil {
				if eerr == io.EOF || eerr == io.ErrUnexpectedEOF {
					if hdr != nil && opts.AllowPartialFiles {
						return hdr, pc, nil
					}
					return nil, nil, formatErr("container", "truncated extended box size")
				}
				return nil, nil, eerr
			}
			extSize := binary.BigEndian.Uint64(eb[:])
			if extSize < 16 {
				return nil, nil, formatErr("container", "invalid extended box size")
			}
			payloadLen = extSize - 16
		default:
			if rawSize < 8 {
				return nil, nil, formatErr("container", "invalid box size")
			}
			payloadLen = uint64(rawSize - 8)
		}
		if boxIdx == 1 {
			if boxType != [4]byte{'f', 't', 'y', 'p'} || unbounded || payloadLen < 12 || (payloadLen-8)%4 != 0 || payloadLen > 1<<20 {
				return nil, nil, formatErr("container", "second box must be ftyp")
			}
			if memErr := addMem(payloadLen, "streaming ftyp box"); memErr != nil {
				return nil, nil, memErr
			}
			ftyp := make([]byte, payloadLen)
			if _, ferr := readExact(ftyp); ferr != nil {
				if ferr == io.EOF || ferr == io.ErrUnexpectedEOF {
					return nil, nil, formatErr("container", "truncated ftyp box")
				}
				return nil, nil, ferr
			}
			if !bytes.Equal(ftyp[:4], []byte("jxl ")) {
				return nil, nil, formatErr("container", "second box must be ftyp")
			}
			minorVer = binary.BigEndian.Uint32(ftyp[4:8])
			if minorVer > 1 {
				return nil, nil, unsupportedErr("container", "unsupported ftyp minor version")
			}
			hasCompat := false
			for off := 8; off < len(ftyp); off += 4 {
				if bytes.Equal(ftyp[off:off+4], []byte("jxl ")) {
					hasCompat = true
					break
				}
			}
			if !hasCompat {
				return nil, nil, formatErr("container", "ftyp box missing jxl compatible brand")
			}
			boxIdx++
			continue
		}
		if boxType == [4]byte{'J', 'X', 'L', ' '} || boxType == [4]byte{'f', 't', 'y', 'p'} {
			return nil, nil, formatErr("container", "duplicate signature or ftyp box")
		}
		if boxType == [4]byte{'j', 'x', 'l', 'l'} {
			if boxIdx != 2 || pc.hasJxll || hasJxlc || hasJxlp || unbounded || payloadLen != 1 {
				return nil, nil, formatErr("container", "invalid jxll box")
			}
			var lv [1]byte
			if _, lerr := readExact(lv[:]); lerr != nil {
				if lerr == io.EOF || lerr == io.ErrUnexpectedEOF {
					return nil, nil, formatErr("container", "truncated jxll box")
				}
				return nil, nil, lerr
			}
			if lv[0] != 5 && lv[0] != 10 {
				return nil, nil, unsupportedErr("container", "unsupported jxll level")
			}
			pc.hasJxll = true
			pc.level = lv[0]
			if err := addMem(40, "streaming box index"); err != nil {
				return nil, nil, err
			}
			pc.boxes = append(pc.boxes, Box{Type: boxType, Data: []byte{lv[0]}})
			pc.boxOffsets = append(pc.boxOffsets, boxOff)
			boxIdx++
			continue
		}
		if boxType == [4]byte{'j', 'x', 'l', 'c'} || boxType == [4]byte{'j', 'x', 'l', 'p'} {
			if err := addMem(40, "streaming box index"); err != nil {
				return nil, nil, err
			}
			pc.boxes = append(pc.boxes, Box{Type: boxType})
			pc.boxOffsets = append(pc.boxOffsets, boxOff)
			if hdr != nil {
				if boxType == [4]byte{'j', 'x', 'l', 'c'} {
					return nil, nil, formatErr("container", "duplicate or conflicting jxlc box")
				}
				if hasJxlc || (!unbounded && payloadLen < 4) {
					return nil, nil, formatErr("container", "invalid jxlp box")
				}
				var idxBytes [4]byte
				if _, ierr := readExact(idxBytes[:]); ierr != nil {
					if ierr == io.EOF || ierr == io.ErrUnexpectedEOF {
						return nil, nil, formatErr("container", "truncated jxlp index")
					}
					return nil, nil, ierr
				}
				idxRaw := binary.BigEndian.Uint32(idxBytes[:])
				isLast := (idxRaw & 0x80000000) != 0
				idx := idxRaw & 0x7fffffff
				if !isLast && idx == 0x7fffffff {
					return nil, nil, formatErr("container", "jxlp index overflow")
				}
				if unbounded && !isLast && (minorVer == 0 || !jxlpEnded) && !opts.AllowPartialFiles {
					return nil, nil, formatErr("container", "unbounded jxlp box must be terminating")
				}
				if minorVer == 0 {
					if jxlpEnded || idx != expectedJxlpIdx {
						return nil, nil, formatErr("container", "out-of-order jxlp index")
					}
					expectedJxlpIdx++
					if isLast {
						jxlpEnded = true
					}
				} else {
					if jxlpParts == nil {
						jxlpParts = make(map[uint32][]byte)
					}
					if _, dup := jxlpParts[idx]; idx < expectedJxlpIdx || dup {
						return nil, nil, formatErr("container", "duplicate jxlp index")
					}
					if isLast {
						if jxlpEnded {
							return nil, nil, formatErr("container", "duplicate terminating jxlp box")
						}
						jxlpEnded = true
						jxlpLastIdx = idx
					}
					if err := addMem(40, "streaming jxlp map"); err != nil {
						return nil, nil, err
					}
					jxlpParts[idx] = nil
				}
				if !unbounded {
					payloadLen -= 4
				}
				if unbounded {
					if verr := validateInfoEOF(); verr != nil {
						return nil, nil, verr
					}
					return hdr, pc, nil
				}
				if serr := seekSkip(payloadLen); serr != nil {
					if opts.AllowPartialFiles && errors.Is(serr, ErrInvalid) {
						return hdr, pc, nil
					}
					return nil, nil, serr
				}
				boxIdx++
				continue
			}
			if boxType == [4]byte{'j', 'x', 'l', 'c'} {
				if hasJxlc || hasJxlp {
					return nil, nil, formatErr("container", "duplicate or conflicting jxlc box")
				}
				hasJxlc = true
			} else {
				if hasJxlc || (!unbounded && payloadLen < 4) {
					return nil, nil, formatErr("container", "invalid jxlp box")
				}
				hasJxlp = true
				var idxBytes [4]byte
				if _, ierr := readExact(idxBytes[:]); ierr != nil {
					if ierr == io.EOF || ierr == io.ErrUnexpectedEOF {
						return nil, nil, formatErr("container", "truncated jxlp index")
					}
					return nil, nil, ierr
				}
				idxRaw := binary.BigEndian.Uint32(idxBytes[:])
				isLast := (idxRaw & 0x80000000) != 0
				idx := idxRaw & 0x7fffffff
				if !isLast && idx == 0x7fffffff {
					return nil, nil, formatErr("container", "jxlp index overflow")
				}
				if unbounded && !isLast && (minorVer == 0 || !jxlpEnded) && !opts.AllowPartialFiles {
					return nil, nil, formatErr("container", "unbounded jxlp box must be terminating")
				}
				if minorVer == 0 {
					if jxlpEnded || idx != expectedJxlpIdx {
						return nil, nil, formatErr("container", "out-of-order jxlp index")
					}
					expectedJxlpIdx++
					if isLast {
						jxlpEnded = true
					}
					if !unbounded {
						payloadLen -= 4
					}
				} else {
					if jxlpParts == nil {
						jxlpParts = make(map[uint32][]byte)
					}
					if _, dup := jxlpParts[idx]; idx < expectedJxlpIdx || dup {
						return nil, nil, formatErr("container", "duplicate jxlp index")
					}
					if isLast {
						if jxlpEnded {
							return nil, nil, formatErr("container", "duplicate terminating jxlp box")
						}
						jxlpEnded = true
						jxlpLastIdx = idx
					}
					usedCS := curTotalMem()
					var part []byte
					var rerr error
					if !unbounded {
						payloadLen -= 4
						part, rerr = readBoundedBoxPayload(ctx, r, payloadLen, limits, &totalRead, usedCS, "streaming jxlp part")
					} else {
						part, rerr = readUnboundedBoxPayload(ctx, r, limits, &totalRead, usedCS, "streaming jxlp part")
					}
					if rerr != nil {
						return nil, nil, rerr
					}
					if err := addMem(40, "streaming jxlp map"); err != nil {
						return nil, nil, err
					}
					jxlpParts[idx] = part
					jxlpBuffered += uint64(len(part))
					for {
						nextPart, ok := jxlpParts[expectedJxlpIdx]
						if !ok {
							break
						}
						csBuf = append(csBuf, nextPart...)
						jxlpBuffered -= uint64(len(nextPart))
						delete(jxlpParts, expectedJxlpIdx)
						expectedJxlpIdx++
					}
					if len(csBuf) > 0 {
						br := newBitReader(csBuf)
						parsedHdr, perr := parseHeaderAligned(br)
						if perr == nil {
							hdr = parsedHdr
							if !canSeek || unbounded {
								if unbounded {
									if verr := validateInfoEOF(); verr != nil {
										return nil, nil, verr
									}
								}
								return hdr, pc, nil
							}
							boxIdx++
							continue
						}
						if shouldStopOnParseErr(br, perr) {
							return nil, nil, perr
						}
					}
					if jxlpEnded && expectedJxlpIdx == jxlpLastIdx+1 && len(jxlpParts) == 0 {
						br := newBitReader(csBuf)
						parsedHdr, perr := parseHeaderAligned(br)
						if perr != nil {
							return nil, nil, perr
						}
						hdr = parsedHdr
						if !canSeek || unbounded {
							return hdr, pc, nil
						}
					}
					boxIdx++
					continue
				}
			}
			rem := payloadLen
			for unbounded || rem > 0 {
				if cerr := ctx.Err(); cerr != nil {
					return nil, nil, cerr
				}
				want := chunkSize
				if !unbounded && uint64(want) > rem {
					want = int(rem)
				}
				chunk := make([]byte, want)
				nr, rerr := r.Read(chunk)
				if nr > 0 {
					totalRead += uint64(nr)
					if limErr := checkLimitsInput(limits, totalRead); limErr != nil {
						return nil, nil, limErr
					}
					nextMem, carry := bits.Add64(curTotalMem(), uint64(nr), 0)
					if carry != 0 {
						nextMem = math.MaxUint64
					}
					if memErr := checkLimitsMemory(limits, nextMem, "streaming header buffer"); memErr != nil {
						return nil, nil, memErr
					}
					if !unbounded {
						rem -= uint64(nr)
					}
					csBuf = append(csBuf, chunk[:nr]...)
					br := newBitReader(csBuf)
					parsedHdr, perr := parseHeaderAligned(br)
					if perr == nil {
						hdr = parsedHdr
						if !canSeek || unbounded {
							return hdr, pc, nil
						}
						if rem > 0 {
							if serr := seekSkip(rem); serr != nil {
								if opts.AllowPartialFiles && errors.Is(serr, ErrInvalid) {
									return hdr, pc, nil
								}
								return nil, nil, serr
							}
						}
						break
					}
					if shouldStopOnParseErr(br, perr) {
						return nil, nil, perr
					}
					if chunkSize < 256*1024 {
						chunkSize *= 2
					}
				}
				if rerr == io.EOF {
					if !unbounded && rem > 0 {
						return nil, nil, formatErr("container", "box extends past end of file")
					}
					break
				}
				if rerr != nil {
					return nil, nil, rerr
				}
			}
			if hdr == nil && (hasJxlc || jxlpEnded) {
				br := newBitReader(csBuf)
				parsedHdr, perr := parseHeaderAligned(br)
				if perr != nil {
					return nil, nil, perr
				}
				hdr = parsedHdr
				if !canSeek || unbounded {
					return hdr, pc, nil
				}
			}
			boxIdx++
			continue
		}
		var rawPayload []byte
		var rerr error
		if unbounded {
			rawPayload, rerr = readUnboundedBoxPayload(ctx, r, limits, &totalRead, curTotalMem(), "streaming metadata box")
		} else {
			rawPayload, rerr = readBoundedBoxPayload(ctx, r, payloadLen, limits, &totalRead, curTotalMem(), "streaming metadata box")
		}
		if rerr != nil {
			if opts.AllowPartialFiles && hdr != nil && errors.Is(rerr, ErrInvalid) {
				return hdr, pc, nil
			}
			return nil, nil, rerr
		}
		if err := addMem(uint64(len(rawPayload)), "streaming metadata box"); err != nil {
			return nil, nil, err
		}
		effType := boxType
		effData := rawPayload
		compressed := false
		if boxType == [4]byte{'b', 'r', 'o', 'b'} {
			if len(rawPayload) < 4 {
				return nil, nil, formatErr("container", "truncated brob box")
			}
			copy(effType[:], rawPayload[:4])
			if isForbiddenBrobType(effType) {
				return nil, nil, formatErr("container", "forbidden payload box type inside brob")
			}
			brobLimits := limits
			totalCur := curTotalMem()
			if limitActive(limits.MaxMemoryBytes) {
				if totalCur >= limits.MaxMemoryBytes {
					return nil, nil, limitErr("memory", limits.MaxMemoryBytes, satAdd1(totalCur), "container payload exceeds memory limit")
				}
				brobLimits.MaxMemoryBytes = limits.MaxMemoryBytes - totalCur
			}
			dec, derr := brotliDecompressCtx(ctx, rawPayload[4:], brobLimits)
			if derr != nil {
				return nil, nil, derr
			}
			if usedMem >= uint64(len(rawPayload)) {
				usedMem -= uint64(len(rawPayload))
			}
			if err := addMem(uint64(len(dec)), "container brob payload exceeds memory limit"); err != nil {
				return nil, nil, err
			}
			effData = dec
			compressed = true
		}
		if err := recordMetaBox(effType, effData, compressed, boxOff); err != nil {
			return nil, nil, err
		}
		if unbounded {
			if hdr != nil {
				if verr := validateInfoEOF(); verr != nil {
					return nil, nil, verr
				}
				return hdr, pc, nil
			}
			return nil, nil, formatErr("container", "container missing codestream box")
		}
		boxIdx++
	}
}

// readAllWithLimits 在输入字节上限、内存上限与Context取消约束下分块读取r的全部字节
// 入参: ctx 用于取消控制的Context, r 输入流读取器, limits 资源上限配置
// 返回: []byte 完整读取的字节切片, error 取消、超限或读取错误
func readAllWithLimits(ctx context.Context, r io.Reader, limits Limits) ([]byte, error) {
	ctx = normalizeContext(ctx)
	var knownRem int
	var hasKnownLen bool
	switch v := r.(type) {
	case *bytes.Reader:
		knownRem, hasKnownLen = v.Len(), true
	case *bytes.Buffer:
		knownRem, hasKnownLen = v.Len(), true
	case *strings.Reader:
		knownRem, hasKnownLen = v.Len(), true
	}
	if hasKnownLen {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if knownRem < 0 {
			knownRem = 0
		}
		if limErr := checkLimitsInput(limits, uint64(knownRem)); limErr != nil {
			return nil, limErr
		}
		if memErr := checkLimitsMemory(limits, uint64(knownRem), "input buffer"); memErr != nil {
			return nil, memErr
		}
		if knownRem == 0 {
			return nil, nil
		}
		out := make([]byte, knownRem)
		n, err := io.ReadFull(r, out)
		if err == io.EOF || err == io.ErrUnexpectedEOF {
			return out[:n], nil
		}
		if err != nil {
			return nil, err
		}
		return out[:n], nil
	}
	var out []byte
	var tmp [32768]byte
	var total uint64
	for {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		nr, err := r.Read(tmp[:])
		if nr > 0 {
			nextTotal, carry := bits.Add64(total, uint64(nr), 0)
			if carry != 0 {
				nextTotal = math.MaxUint64
			}
			if limErr := checkLimitsInput(limits, nextTotal); limErr != nil {
				return nil, limErr
			}
			if memErr := checkLimitsMemory(limits, nextTotal, "input buffer"); memErr != nil {
				return nil, memErr
			}
			total = nextTotal
			out = append(out, tmp[:nr]...)
		}
		if err == io.EOF {
			return out, nil
		}
		if err != nil {
			return nil, err
		}
	}
}

// readBoundedBoxPayload 按安全分块策略从r读取精确payloadLen字节载荷，避免依据未验证盒头声明直接一次性大内存分配
// 入参: ctx 用于取消控制的Context, r 输入流读取器, payloadLen 盒头声明的载荷字节数, limits 资源上限配置, totalRead 已读总字节数指针, usedMem 当前已占用内存字节数, detail 超限错误说明
// 返回: []byte 完整读取的载荷切片, error 取消、超限、截断或读取错误
func readBoundedBoxPayload(ctx context.Context, r io.Reader, payloadLen uint64, limits Limits, totalRead *uint64, usedMem uint64, detail string) ([]byte, error) {
	limits = normalizeLimits(limits)
	if limitActive(limits.MaxMemoryBytes) {
		needMem, carry := bits.Add64(usedMem, payloadLen, 0)
		if carry != 0 {
			needMem = math.MaxUint64
		}
		if carry != 0 || needMem > limits.MaxMemoryBytes {
			return nil, limitErr("memory", limits.MaxMemoryBytes, needMem, detail)
		}
	}
	if limitActive(limits.MaxInputBytes) {
		needIn, carry := bits.Add64(*totalRead, payloadLen, 0)
		if carry != 0 {
			needIn = math.MaxUint64
		}
		if carry != 0 || needIn > limits.MaxInputBytes {
			return nil, limitErr("input", limits.MaxInputBytes, needIn, "input size exceeds limit")
		}
	}
	if payloadLen == 0 {
		return nil, nil
	}
	initCap := int(min(payloadLen, 65536))
	buf := make([]byte, 0, initCap)
	var tmp [32768]byte
	rem := payloadLen
	for rem > 0 {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		want := len(tmp)
		if rem < uint64(want) {
			want = int(rem)
		}
		nr, err := r.Read(tmp[:want])
		if nr > 0 {
			nextTotal, cIn := bits.Add64(*totalRead, uint64(nr), 0)
			if cIn != 0 {
				nextTotal = math.MaxUint64
			}
			*totalRead = nextTotal
			buf = append(buf, tmp[:nr]...)
			rem -= uint64(nr)
		}
		if err == io.EOF {
			if rem > 0 {
				return nil, formatErr("container", "box extends past end of file")
			}
			break
		}
		if err != nil {
			return nil, err
		}
	}
	return buf, nil
}

// readUnboundedBoxPayload 在输入字节、内存双重限额与Context取消约束下读取持续至流末尾的无界容器盒载荷
// 入参: ctx 用于取消控制的Context, r 输入流读取器, limits 资源上限配置, totalRead 已读总字节数指针, usedMem 当前已占用内存字节数, detail 超限错误说明
// 返回: []byte 读取得到的载荷切片, error 取消、超限或读取错误
func readUnboundedBoxPayload(ctx context.Context, r io.Reader, limits Limits, totalRead *uint64, usedMem uint64, detail string) ([]byte, error) {
	limits = normalizeLimits(limits)
	if (limitActive(limits.MaxInputBytes) && *totalRead >= limits.MaxInputBytes) || (limitActive(limits.MaxMemoryBytes) && usedMem >= limits.MaxMemoryBytes) {
		var probe [1]byte
		for {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			nr, err := r.Read(probe[:])
			if nr > 0 {
				if limitActive(limits.MaxInputBytes) && *totalRead >= limits.MaxInputBytes {
					req, carry := bits.Add64(*totalRead, uint64(nr), 0)
					if carry != 0 {
						req = math.MaxUint64
					}
					return nil, limitErr("input", limits.MaxInputBytes, req, "input size exceeds limit")
				}
				req, carry := bits.Add64(usedMem, uint64(nr), 0)
				if carry != 0 {
					req = math.MaxUint64
				}
				return nil, limitErr("memory", limits.MaxMemoryBytes, req, detail)
			}
			if err == io.EOF {
				return nil, nil
			}
			if err != nil {
				return nil, err
			}
		}
	}
	remLim := limits
	if limitActive(limits.MaxInputBytes) {
		remLim.MaxInputBytes = limits.MaxInputBytes - *totalRead
	}
	if limitActive(limits.MaxMemoryBytes) {
		remLim.MaxMemoryBytes = limits.MaxMemoryBytes - usedMem
	}
	data, err := readAllWithLimits(ctx, r, remLim)
	if err != nil {
		var le *LimitError
		if errors.As(err, &le) {
			if le.Resource == "input" {
				req, carry := bits.Add64(*totalRead, le.Required, 0)
				if carry != 0 {
					req = math.MaxUint64
				}
				return nil, limitErr("input", limits.MaxInputBytes, req, "input size exceeds limit")
			}
			if le.Resource == "memory" {
				req, carry := bits.Add64(usedMem, le.Required, 0)
				if carry != 0 {
					req = math.MaxUint64
				}
				return nil, limitErr("memory", limits.MaxMemoryBytes, req, detail)
			}
		}
		return nil, err
	}
	nextTotal, carry := bits.Add64(*totalRead, uint64(len(data)), 0)
	if carry != 0 {
		nextTotal = math.MaxUint64
	}
	*totalRead = nextTotal
	if limErr := checkLimitsInput(limits, *totalRead); limErr != nil {
		return nil, limErr
	}
	return data, nil
}

// brotliDecompress 解压brob盒中的Brotli载荷并按Limits.MaxMemoryBytes限制输出大小
// 入参: src Brotli压缩字节切片, limits 资源上限配置
// 返回: []byte 解压后的原始字节切片, error 解压失败或超过内存上限时返回错误
func brotliDecompress(src []byte, limits Limits) ([]byte, error) {
	return brotliDecompressCtx(context.Background(), src, limits)
}

// brotliDecompressCtx 在上下文取消与内存预算约束下解压brob盒中的Brotli载荷
// 入参: ctx 用于取消控制的上下文, src Brotli压缩字节切片, limits 资源上限配置
// 返回: []byte 解压后的原始字节切片, error 取消、解压失败或超过内存上限时返回错误
func brotliDecompressCtx(ctx context.Context, src []byte, limits Limits) ([]byte, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(src) == 0 {
		return nil, formatErr("brotli", "empty brotli stream")
	}
	limits = normalizeLimits(limits)
	br := bytes.NewReader(src)
	r := brotli.NewReader(br)
	hasLimit := limitActive(limits.MaxMemoryBytes)
	var out []byte
	var chunk [32768]byte
	for {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		want := len(chunk)
		if hasLimit {
			if uint64(len(out)) >= limits.MaxMemoryBytes {
				var extra [1]byte
				n, err := r.Read(extra[:])
				if n > 0 {
					return nil, limitErr("memory", limits.MaxMemoryBytes, satAdd1(uint64(len(out))), "brotli payload exceeds memory limit")
				}
				if err == io.EOF {
					break
				}
				if err != nil {
					return nil, wrapFormatErr("brotli", "decompress failed", err)
				}
				continue
			}
			rem := limits.MaxMemoryBytes - uint64(len(out))
			if rem < uint64(want) {
				want = int(rem)
			}
		}
		n, err := r.Read(chunk[:want])
		if n > 0 {
			out = append(out, chunk[:n]...)
		}
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, wrapFormatErr("brotli", "decompress failed", err)
		}
	}
	if br.Len() > 0 {
		return nil, formatErr("brotli", "trailing bytes after brotli stream")
	}
	return out, nil
}

// brotliCompress 按指定压缩等级将字节切片压缩为Brotli载荷
// 入参: src 原始字节切片, quality Brotli压缩质量等级
// 返回: []byte 压缩后的字节切片, error 压缩写入失败时返回错误
func brotliCompress(src []byte, quality int) ([]byte, error) {
	if quality < brotli.BestSpeed {
		quality = brotli.DefaultCompression
	}
	if quality > brotli.BestCompression {
		quality = brotli.BestCompression
	}
	var buf bytes.Buffer
	w := brotli.NewWriterLevel(&buf, quality)
	if _, err := w.Write(src); err != nil {
		return nil, err
	}
	if err := w.Close(); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// parseFrameIndex 解析jxli帧索引盒中的时间基与关键帧索引条目
// 入参: data jxli盒原始载荷, limits 资源上限配置
// 返回: *FrameIndex 帧索引结构, error 载荷截断、超限或参数非法时返回错误
func parseFrameIndex(data []byte, limits Limits) (*FrameIndex, error) {
	nf, n, err := readVarint63(data)
	if err != nil || nf == 0 {
		return nil, formatErr("jxli", "invalid frame count")
	}
	pos := n
	if pos+8 > len(data) {
		return nil, formatErr("jxli", "truncated tick unit")
	}
	tNum := binary.BigEndian.Uint32(data[pos : pos+4])
	tDen := binary.BigEndian.Uint32(data[pos+4 : pos+8])
	pos += 8
	if tNum == 0 || tDen == 0 {
		return nil, formatErr("jxli", "zero tick unit")
	}
	if nf > uint64(len(data)-pos)/3 {
		return nil, formatErr("jxli", "frame index entry count exceeds box length")
	}
	hi, memNeed := bits.Mul64(nf, 24)
	if hi != 0 {
		memNeed = math.MaxUint64
	}
	if err := checkLimitsMemory(limits, memNeed, "jxli frame index"); err != nil {
		return nil, err
	}
	entries := make([]FrameIndexEntry, 0, min(nf, 1024))
	for i := range nf {
		off, n1, err := readVarint63(data[pos:])
		if err != nil {
			return nil, formatErr("jxli", "truncated entry offset")
		}
		pos += n1
		dur, n2, err := readVarint63(data[pos:])
		if err != nil {
			return nil, formatErr("jxli", "truncated entry duration")
		}
		pos += n2
		fc, n3, err := readVarint63(data[pos:])
		if err != nil {
			return nil, formatErr("jxli", "truncated entry frame count")
		}
		pos += n3
		if fc == 0 {
			return nil, formatErr("jxli", "non-positive frame delta in jxli entry")
		}
		if i > 0 && off == 0 {
			return nil, formatErr("jxli", "non-positive offset delta in jxli entry")
		}
		entries = append(entries, FrameIndexEntry{
			OffsetDelta: off,
			Duration:    dur,
			FrameCount:  fc,
		})
	}
	if pos != len(data) {
		return nil, formatErr("jxli", "trailing bytes in jxli box")
	}
	return &FrameIndex{
		TNum:    tNum,
		TDen:    tDen,
		Entries: entries,
	}, nil
}

// encodeFrameIndex 将FrameIndex结构序列化为jxli盒载荷字节
// 入参: fi 帧索引结构
// 返回: []byte 序列化后的jxli载荷, error 索引为空或时间基非法时返回错误
func encodeFrameIndex(fi *FrameIndex) ([]byte, error) {
	if fi == nil || fi.TNum == 0 || fi.TDen == 0 || len(fi.Entries) == 0 {
		return nil, formatErr("jxli", "invalid frame index")
	}
	const maxVarint63 = (uint64(1) << 63) - 1
	if uint64(len(fi.Entries)) > maxVarint63 {
		return nil, formatErr("jxli", "frame index count exceeds 63-bit limit")
	}
	out := appendVarint(nil, uint64(len(fi.Entries)))
	out = binary.BigEndian.AppendUint32(out, fi.TNum)
	out = binary.BigEndian.AppendUint32(out, fi.TDen)
	for i, e := range fi.Entries {
		if e.FrameCount == 0 {
			return nil, formatErr("jxli", "non-positive frame delta in jxli entry")
		}
		if i > 0 && e.OffsetDelta == 0 {
			return nil, formatErr("jxli", "non-positive offset delta in jxli entry")
		}
		if e.OffsetDelta > maxVarint63 || e.Duration > maxVarint63 || e.FrameCount > maxVarint63 {
			return nil, formatErr("jxli", "frame index entry exceeds 63-bit varint limit")
		}
		out = appendVarint(out, e.OffsetDelta)
		out = appendVarint(out, e.Duration)
		out = appendVarint(out, e.FrameCount)
	}
	return out, nil
}

// parseGainMap 解析ISO/IEC 18181-2 jhgm HDR增益图盒的元数据、替代色彩配置与内嵌码流
// 入参: data jhgm盒原始载荷, limits 资源上限配置
// 返回: *GainMap 增益图结构, error 版本不支持、载荷截断或ICC解码失败时返回错误
func parseGainMap(data []byte, limits Limits) (*GainMap, error) {
	return parseGainMapCtx(context.Background(), data, limits)
}

// parseGainMapCtx 在上下文取消与资源限制下解析ISO/IEC 18181-2 jhgm HDR增益图盒
// 入参: ctx 用于取消控制的上下文, data jhgm盒原始载荷, limits 资源上限配置
// 返回: *GainMap 增益图结构, error 取消、超限、版本不支持、载荷截断或ICC解码失败时返回错误
func parseGainMapCtx(ctx context.Context, data []byte, limits Limits) (*GainMap, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	limits = normalizeLimits(limits)
	if len(data) < 3 {
		return nil, formatErr("jhgm", "truncated gain map box")
	}
	version := data[0]
	if version != 0 {
		return nil, unsupportedErr("jhgm", "unsupported jhgm version")
	}
	metaSize := int(binary.BigEndian.Uint16(data[1:3]))
	pos := 3
	if pos+metaSize+1 > len(data) {
		return nil, formatErr("jhgm", "truncated gain map metadata")
	}
	var usedMem uint64
	addMem := func(n uint64, detail string) error {
		next, carry := bits.Add64(usedMem, n, 0)
		if carry != 0 {
			next = math.MaxUint64
		}
		if err := checkLimitsMemory(limits, next, detail); err != nil {
			return err
		}
		usedMem = next
		return nil
	}
	if err := addMem(uint64(metaSize), "jhgm gain map metadata exceeds memory limit"); err != nil {
		return nil, err
	}
	gm := &GainMap{
		Version:  version,
		Metadata: append([]byte(nil), data[pos:pos+metaSize]...),
	}
	pos += metaSize
	altCESize := int(data[pos])
	pos++
	if pos+altCESize+4 > len(data) {
		return nil, formatErr("jhgm", "truncated gain map colour encoding")
	}
	if altCESize > 0 {
		br := newBitReader(data[pos : pos+altCESize])
		ce, err := readColorEncoding(br)
		if err != nil {
			return nil, err
		}
		if err := br.zeroPadToByte(); err != nil {
			return nil, err
		}
		if br.byteOffset() != altCESize {
			return nil, formatErr("jhgm", "trailing bytes in gain map colour encoding")
		}
		gm.HasAltColor = true
		gm.AltColorEncoding = ce
		pos += altCESize
	}
	altICCSize := uint64(binary.BigEndian.Uint32(data[pos : pos+4]))
	pos += 4
	if altICCSize > uint64(len(data)-pos) {
		return nil, formatErr("jhgm", "truncated gain map ICC")
	}
	if gm.HasAltColor && gm.AltColorEncoding.WantICC && altICCSize == 0 {
		return nil, formatErr("jhgm", "alt_colour_encoding.want_icc requires non-empty alt_icc")
	}
	if altICCSize > 0 {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		iccLim := limits
		if limitActive(limits.MaxMemoryBytes) {
			if usedMem >= limits.MaxMemoryBytes {
				return nil, limitErr("memory", limits.MaxMemoryBytes, satAdd1(usedMem), "jhgm gain map ICC exceeds memory limit")
			}
			iccLim.MaxMemoryBytes = limits.MaxMemoryBytes - usedMem
		}
		br := newBitReader(data[pos : pos+int(altICCSize)])
		icc, err := decodeICCProfileCtx(ctx, br, iccLim)
		if err != nil {
			return nil, err
		}
		if err := br.zeroPadToByte(); err != nil {
			return nil, err
		}
		if uint64(br.byteOffset()) != altICCSize {
			return nil, formatErr("jhgm", "trailing bytes in gain map ICC")
		}
		if err := addMem(uint64(len(icc)), "jhgm gain map ICC exceeds memory limit"); err != nil {
			return nil, err
		}
		gm.AltICC = icc
		pos += int(altICCSize)
	}
	cs := data[pos:]
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(cs) > 0 {
		total, carry := bits.Add64(usedMem, uint64(len(cs)), 0)
		if carry != 0 {
			total = math.MaxUint64
		}
		if err := checkLimitsMemory(limits, total, "jhgm gain map codestream exceeds memory limit"); err != nil {
			return nil, err
		}
		switch detectFormat(cs) {
		case FormatCodestream:
		case FormatContainer:
			nestedLim := limits
			if limitActive(limits.MaxMemoryBytes) {
				nestedLim.MaxMemoryBytes = limits.MaxMemoryBytes - usedMem
			}
			if _, err := parseContainerInternalCtx(ctx, cs, nestedLim, false, true); err != nil {
				return nil, err
			}
		default:
			return nil, formatErr("jhgm", "gain map payload must be a JXL codestream or container")
		}
		dst := make([]byte, len(cs))
		for off := 0; off < len(cs); off += 65536 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			end := min(off+65536, len(cs))
			copy(dst[off:end], cs[off:end])
		}
		gm.Codestream = dst
	}
	return gm, nil
}

// validateGainMap 快速校验GainMap版本、长度、替代色彩一致性与内嵌增益图合法性而不触发完整编码
// 入参: gm 待校验的增益图结构, limits 内嵌容器解析的资源上限配置
// 返回: error 增益图参数非法或含嵌套jhgm盒时返回错误
func validateGainMap(gm *GainMap, limits Limits) error {
	if gm == nil {
		return formatErr("jhgm", "nil gain map")
	}
	if gm.Version != 0 {
		return unsupportedErr("jhgm", "unsupported jhgm version")
	}
	if len(gm.Metadata) > 0xffff {
		return formatErr("jhgm", "gain map metadata exceeds 65535 bytes")
	}
	if len(gm.AltICC) == 0 && gm.HasAltColor && gm.AltColorEncoding.WantICC {
		return formatErr("jhgm", "alt_colour_encoding.want_icc requires non-empty AltICC")
	}
	if len(gm.Codestream) > 0 {
		switch detectFormat(gm.Codestream) {
		case FormatCodestream:
		case FormatContainer:
			if _, err := parseContainerInternalCtx(context.Background(), gm.Codestream, limits, false, true); err != nil {
				return err
			}
		default:
			return formatErr("jhgm", "gain map payload must be a JXL codestream or container")
		}
	}
	return nil
}

// encodeGainMap 将GainMap结构编码为ISO/IEC 18181-2 jhgm盒载荷字节
// 入参: gm 增益图结构
// 返回: []byte 序列化后的jhgm载荷, error 增益图为空、版本不支持或字段长度超限时返回错误
func encodeGainMap(gm *GainMap) ([]byte, error) {
	if err := validateGainMap(gm, Limits{}); err != nil {
		return nil, err
	}
	var buf bytes.Buffer
	buf.WriteByte(gm.Version)
	var u16 [2]byte
	binary.BigEndian.PutUint16(u16[:], uint16(len(gm.Metadata)))
	buf.Write(u16[:])
	buf.Write(gm.Metadata)
	var altCEBytes []byte
	if gm.HasAltColor {
		bw := newBitWriter(32)
		if err := writeColorEncoding(bw, gm.AltColorEncoding); err != nil {
			return nil, err
		}
		altCEBytes = bw.bytes()
		if len(altCEBytes) > 255 {
			return nil, formatErr("jhgm", "encoded alternate colour encoding exceeds 255 bytes")
		}
	}
	buf.WriteByte(byte(len(altCEBytes)))
	buf.Write(altCEBytes)
	var altICCBytes []byte
	if len(gm.AltICC) > 0 {
		bw := newBitWriter(len(gm.AltICC))
		if err := encodeICCProfile(bw, gm.AltICC); err != nil {
			return nil, err
		}
		altICCBytes = bw.bytes()
		if uint64(len(altICCBytes)) > 0xffffffff {
			return nil, formatErr("jhgm", "encoded gain map ICC exceeds 4GiB")
		}
	}
	var u32 [4]byte
	binary.BigEndian.PutUint32(u32[:], uint32(len(altICCBytes)))
	buf.Write(u32[:])
	buf.Write(altICCBytes)
	buf.Write(gm.Codestream)
	return buf.Bytes(), nil
}

// appendBox 按ISOBMFF盒格式向目标切片追加32位或64位扩展长度的顶层盒
// 入参: dst 目标字节切片, boxType 4字节盒类型标识, payload 盒载荷字节
// 返回: []byte 追加后的字节切片
func appendBox(dst []byte, boxType [4]byte, payload []byte) []byte {
	total := uint64(len(payload)) + 8
	if total <= 0xffffffff {
		dst = binary.BigEndian.AppendUint32(dst, uint32(total))
		dst = append(dst, boxType[:]...)
		return append(dst, payload...)
	}
	dst = binary.BigEndian.AppendUint32(dst, 1)
	dst = append(dst, boxType[:]...)
	dst = binary.BigEndian.AppendUint64(dst, uint64(len(payload))+16)
	return append(dst, payload...)
}

// isForbiddenBrobType 判断指定盒类型是否禁止嵌套在brob压缩盒中
// 入参: boxType 4字节盒类型标识
// 返回: bool 是否禁止嵌套在brob内
func isForbiddenBrobType(boxType [4]byte) bool {
	return boxType == [4]byte{'b', 'r', 'o', 'b'} || boxType == [4]byte{'j', 'b', 'r', 'd'} ||
		boxType == [4]byte{'f', 't', 'y', 'p'} || boxType == [4]byte{'J', 'X', 'L', ' '} ||
		(boxType[0] == 'j' && boxType[1] == 'x' && boxType[2] == 'l')
}

// isReservedCoreBoxType 判断指定盒类型是否为容器核心保留盒（禁止通过ExtraBoxes重复注入）
// 入参: boxType 4字节盒类型标识
// 返回: bool 是否为核心保留盒类型
func isReservedCoreBoxType(boxType [4]byte) bool {
	return isForbiddenBrobType(boxType) || boxType == [4]byte{'j', 'h', 'g', 'm'}
}

// appendMaybeCompressedBox 追加原始顶层盒或将其经Brotli压缩后包装为brob盒
// 入参: dst 目标字节切片, boxType 4字节盒类型标识, payload 盒载荷字节, compress 是否启用Brotli压缩, brotliEffort Brotli压缩等级（0使用默认等级）
// 返回: []byte 追加后的字节切片, error 盒型非法或压缩失败时返回错误
func appendMaybeCompressedBox(dst []byte, boxType [4]byte, payload []byte, compress bool, brotliEffort int) ([]byte, error) {
	if !compress {
		return appendBox(dst, boxType, payload), nil
	}
	if isForbiddenBrobType(boxType) {
		return nil, formatErr("container", "forbidden payload box type inside brob")
	}
	level := brotliEffort
	if level <= 0 {
		level = brotli.DefaultCompression
	}
	comp, err := brotliCompress(payload, level)
	if err != nil {
		return nil, err
	}
	brobPayload := make([]byte, 4+len(comp))
	copy(brobPayload[:4], boxType[:])
	copy(brobPayload[4:], comp)
	return appendBox(dst, [4]byte{'b', 'r', 'o', 'b'}, brobPayload), nil
}

// buildContainer 按JXL容器规范封装签名盒、ftyp盒、元数据盒、jbrd盒与jxlc/jxlp码流盒
// 入参: codestream 完整JXL码流, level jxll档次（0或5省略）, exif 主Exif数据, exifOffset 首条Exif的TIFF偏移, exifOffsets 多条Exif对应的TIFF偏移列表, exifs 多条Exif列表, xmls XMP/XML列表, jumbfs JUMBF列表, fi 可选帧索引, gm 可选增益图, jbrd 可选JPEG重建数据, extraBoxes 自定义扩展盒列表, compressMeta 是否压缩元数据盒, brotliEffort Brotli压缩等级, partialSize jxlp分片字节大小（非正数使用jxlc）, headerLen 首个jxlp分片优先对齐的码流头长度
// 返回: []byte 封装完成的JXL容器字节切片, error 子盒序列化或压缩失败时返回错误
func buildContainer(codestream []byte, level uint8, exif []byte, exifOffset uint32, exifOffsets []uint32, exifs [][]byte, xmls [][]byte, jumbfs [][]byte, fi *FrameIndex, gm *GainMap, jbrd []byte, extraBoxes []Box, compressMeta bool, brotliEffort int, partialSize int, headerLen int) ([]byte, error) {
	if level != 0 && level != 5 && level != 10 {
		return nil, unsupportedErr("container", "unsupported jxll level")
	}
	out := make([]byte, 0, len(codestream)+256)
	out = append(out, jxlContainerSig...)
	out = append(out, jxlFtypBox...)
	if level != 0 && level != 5 {
		out = appendBox(out, [4]byte{'j', 'x', 'l', 'l'}, []byte{level})
	}
	usePartial := partialSize > 0
	var nextJxlpIdx uint32
	csPos := 0
	if usePartial {
		firstChunk := 0
		if len(jbrd) > 0 && headerLen > 0 && headerLen < len(codestream) {
			firstChunk = headerLen
		} else if len(codestream) > partialSize {
			firstChunk = partialSize
		}
		if firstChunk > 0 {
			chunk := codestream[:firstChunk]
			csPos = firstChunk
			jxlpPayload := make([]byte, 4+len(chunk))
			binary.BigEndian.PutUint32(jxlpPayload[:4], nextJxlpIdx)
			copy(jxlpPayload[4:], chunk)
			out = appendBox(out, [4]byte{'j', 'x', 'l', 'p'}, jxlpPayload)
			nextJxlpIdx++
		}
	}
	if fi != nil {
		fiData, err := encodeFrameIndex(fi)
		if err != nil {
			return nil, err
		}
		out = appendBox(out, [4]byte{'j', 'x', 'l', 'i'}, fiData)
	}
	if len(jbrd) > 0 {
		out = appendBox(out, [4]byte{'j', 'b', 'r', 'd'}, jbrd)
	}
	var err error
	out, err = appendContainerMetaBoxes(out, exif, exifOffset, exifs, exifOffsets, xmls, jumbfs, gm, compressMeta, brotliEffort)
	if err != nil {
		return nil, err
	}
	if usePartial {
		for csPos < len(codestream) || nextJxlpIdx == 0 {
			if nextJxlpIdx > 0x7fffffff {
				return nil, formatErr("container", "jxlp index overflow")
			}
			end := min(csPos+partialSize, len(codestream))
			chunk := codestream[csPos:end]
			csPos = end
			idx := nextJxlpIdx
			if csPos >= len(codestream) {
				idx |= 0x80000000
			} else if nextJxlpIdx == 0x7fffffff {
				return nil, formatErr("container", "jxlp index overflow")
			}
			jxlpPayload := make([]byte, 4+len(chunk))
			binary.BigEndian.PutUint32(jxlpPayload[:4], idx)
			copy(jxlpPayload[4:], chunk)
			out = appendBox(out, [4]byte{'j', 'x', 'l', 'p'}, jxlpPayload)
			nextJxlpIdx++
			if csPos >= len(codestream) {
				break
			}
		}
	} else {
		out = appendBox(out, [4]byte{'j', 'x', 'l', 'c'}, codestream)
	}
	for _, b := range extraBoxes {
		if isReservedCoreBoxType(b.Type) {
			return nil, formatErr("container", "reserved core box type not allowed in ExtraBoxes")
		}
		var err error
		out, err = appendMaybeCompressedBox(out, b.Type, b.Data, b.Compressed, brotliEffort)
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

// appendContainerMetaBoxes 将Exif、XMP、JUMBF与HDR增益图元数据依次按需压缩并封装写入目标容器缓冲
// 入参: out 已有容器输出缓冲, exif 单个主Exif载荷, exifOffset 主Exif TIFF偏移, exifs 全部Exif载荷切片, exifOffsets 对应Exif偏移切片, xmls XMP载荷切片, jumbfs JUMBF载荷切片, gm 可选HDR增益图, compressMeta 是否Brotli压缩元数据, brotliEffort Brotli压缩等级
// 返回: []byte 追加元数据盒后的容器缓冲, error 元数据校验或压缩错误
func appendContainerMetaBoxes(
	out []byte,
	exif []byte,
	exifOffset uint32,
	exifs [][]byte,
	exifOffsets []uint32,
	xmls [][]byte,
	jumbfs [][]byte,
	gm *GainMap,
	compressMeta bool,
	brotliEffort int,
) ([]byte, error) {
	var allExifs [][]byte
	var allOffsets []uint32
	if len(exif) > 0 && (len(exifs) == 0 || !bytes.Equal(exif, exifs[0])) {
		allExifs = append(allExifs, exif)
		allOffsets = append(allOffsets, exifOffset)
	}
	for i, ex := range exifs {
		allExifs = append(allExifs, ex)
		var off uint32
		if i < len(exifOffsets) {
			off = exifOffsets[i]
		} else if i == 0 && len(allOffsets) == 0 {
			off = exifOffset
		}
		allOffsets = append(allOffsets, off)
	}
	for i, ex := range allExifs {
		if len(ex) == 0 {
			continue
		}
		off := allOffsets[i]
		if uint64(off) > uint64(len(ex)) {
			return nil, formatErr("container", "Exif tiff_header_offset exceeds payload")
		}
		exifBuf := make([]byte, 4+len(ex))
		binary.BigEndian.PutUint32(exifBuf[:4], off)
		copy(exifBuf[4:], ex)
		var err error
		out, err = appendMaybeCompressedBox(out, [4]byte{'E', 'x', 'i', 'f'}, exifBuf, compressMeta, brotliEffort)
		if err != nil {
			return nil, err
		}
	}
	for _, x := range xmls {
		if x == nil {
			continue
		}
		var err error
		out, err = appendMaybeCompressedBox(out, [4]byte{'x', 'm', 'l', ' '}, x, compressMeta, brotliEffort)
		if err != nil {
			return nil, err
		}
	}
	for _, j := range jumbfs {
		if len(j) == 0 {
			continue
		}
		var err error
		out, err = appendMaybeCompressedBox(out, [4]byte{'j', 'u', 'm', 'b'}, j, compressMeta, brotliEffort)
		if err != nil {
			return nil, err
		}
	}
	if gm != nil {
		gmData, err := encodeGainMap(gm)
		if err != nil {
			return nil, err
		}
		out = appendBox(out, [4]byte{'j', 'h', 'g', 'm'}, gmData)
	}
	return out, nil
}

// newMemoryCodestreamSource 构造基于只读内存字节切片的零拷贝码流访问源
// 入参: data 码流字节切片
// 返回: *codestreamSource 码流随机访问源
func newMemoryCodestreamSource(data []byte) *codestreamSource {
	return &codestreamSource{
		data:  data,
		total: int64(len(data)),
	}
}

// newReaderAtCodestreamSource 构造基于io.ReaderAt物理分段映射的按需随机访问码流源
// 入参: ra 底层随机读取器, segs 按逻辑码流偏移有序排列的物理分段表, total 逻辑码流总字节长度
// 返回: *codestreamSource 码流随机访问源
func newReaderAtCodestreamSource(ra io.ReaderAt, segs []csSegment, total int64) *codestreamSource {
	return &codestreamSource{
		ra:    ra,
		segs:  segs,
		total: total,
	}
}

// readExactAt 从底层io.ReaderAt在指定物理偏移精确读取buf字节并在读取前检查Context取消
// 入参: ctx 用于取消控制的Context, r 底层随机读取器, buf 目标缓冲, off 物理起始偏移
// 返回: error 取消、读取不足或I/O错误
func readExactAt(ctx context.Context, r io.ReaderAt, buf []byte, off int64) error {
	for got := 0; got < len(buf); {
		if err := ctx.Err(); err != nil {
			return err
		}
		n, err := r.ReadAt(buf[got:], off+int64(got))
		got += n
		if got == len(buf) {
			return nil
		}
		if err != nil {
			return err
		}
		if n == 0 {
			return io.ErrUnexpectedEOF
		}
	}
	return nil
}

// parseContainerOrCodestreamAt 基于io.ReaderAt按需扫描JXL裸码流或ISOBMFF容器元数据并建立稀疏分段码流映射表，不一次性拷贝整份主码流
// 入参: ctx 用于取消控制的Context, r 随机读取器, size 输入总字节长度, limits 资源上限配置, allowPartial 是否允许截断或不完整容器
// 返回: *parsedContainer 解析得到的容器元信息与稀疏码流源, error 取消、超限、读取或格式错误
func parseContainerOrCodestreamAt(ctx context.Context, r io.ReaderAt, size int64, limits Limits, allowPartial bool) (*parsedContainer, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	limits = normalizeLimits(limits)
	if size < 0 {
		return nil, formatErr("container", "negative reader size")
	}
	if err := checkLimitsInput(limits, uint64(size)); err != nil {
		return nil, err
	}
	if size < 2 {
		return nil, formatErr("container", "unrecognized JXL signature")
	}
	headLen := min(size, int64(len(jxlContainerSig)))
	var sig [12]byte
	if err := readExactAt(ctx, r, sig[:headLen], 0); err != nil {
		return nil, err
	}
	if bytes.Equal(sig[:2], jxlCodestreamSig) {
		segs := []csSegment{{csOff: 0, physOff: 0, length: size}}
		return &parsedContainer{
			format: FormatCodestream,
			level:  5,
			source: newReaderAtCodestreamSource(r, segs, size),
		}, nil
	}
	if headLen < int64(len(jxlContainerSig)) || !bytes.Equal(sig[:], jxlContainerSig) {
		return nil, formatErr("container", "unrecognized JXL signature")
	}
	return parseContainerAt(ctx, r, size, limits, allowPartial)
}

// parseContainerAt 基于io.ReaderAt仅读取容器盒头与元数据盒并记录jxlc/jxlp物理偏移分段，避免主码流全量拷贝
// 入参: ctx 用于取消控制的Context, r 随机读取器, size 容器总字节长度, limits 资源上限配置, allowPartial 是否允许截断或不完整容器
// 返回: *parsedContainer 解析得到的容器元信息与稀疏码流源, error 取消、超限、读取或结构错误
func parseContainerAt(ctx context.Context, r io.ReaderAt, size int64, limits Limits, allowPartial bool) (*parsedContainer, error) {
	if size < int64(len(jxlContainerSig)+len(jxlFtypBox)) {
		return nil, formatErr("container", "truncated JXL container")
	}
	res := &parsedContainer{
		format: FormatContainer,
		level:  5,
	}
	pos := int64(len(jxlContainerSig))
	boxIdx := 1
	var hasJxlc bool
	var hasJxlp bool
	var jxlpEnded bool
	var expectedJxlpIdx uint32
	var jxlpLastIdx uint32
	var minorVer uint32
	var seenJxli, seenJhgm, seenJbrd bool
	var usedMem uint64
	var orderedSegs []csSegment
	var partSegs map[uint32]csSegment
	var totalCS int64
	addMem := func(n uint64, detail string) error {
		sum, carry := bits.Add64(usedMem, n, 0)
		if carry != 0 {
			sum = math.MaxUint64
		}
		usedMem = sum
		return checkLimitsMemory(limits, usedMem, detail)
	}
	hasPartialCS := func() bool {
		return hasJxlc || len(orderedSegs) > 0 || len(partSegs) > 0
	}
	for pos < size {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if size-pos < 8 {
			if allowPartial && hasPartialCS() {
				break
			}
			return nil, formatErr("container", "truncated box header")
		}
		var bh [8]byte
		if err := readExactAt(ctx, r, bh[:], pos); err != nil {
			return nil, err
		}
		rawSize := binary.BigEndian.Uint32(bh[:4])
		var boxType [4]byte
		copy(boxType[:], bh[4:8])
		hdrLen := int64(8)
		var boxSize uint64
		var payloadEnd int64
		truncatedBox := false
		switch rawSize {
		case 0:
			payloadEnd = size
		case 1:
			if size-pos < 16 {
				if allowPartial && hasPartialCS() {
					truncatedBox = true
					break
				}
				return nil, formatErr("container", "truncated extended box size")
			}
			var eb [8]byte
			if err := readExactAt(ctx, r, eb[:], pos+8); err != nil {
				return nil, err
			}
			boxSize = binary.BigEndian.Uint64(eb[:])
			if boxSize < 16 {
				return nil, formatErr("container", "invalid extended box size")
			}
			hdrLen = 16
		default:
			if rawSize < 8 {
				return nil, formatErr("container", "invalid box size")
			}
			boxSize = uint64(rawSize)
		}
		if boxSize > 0 {
			if boxSize > uint64(size-pos) {
				if allowPartial && (boxType == [4]byte{'j', 'x', 'l', 'c'} || boxType == [4]byte{'j', 'x', 'l', 'p'}) {
					payloadEnd = size
					truncatedBox = true
				} else if allowPartial && hasPartialCS() {
					truncatedBox = true
				} else {
					return nil, formatErr("container", "box extends past end of file")
				}
			} else {
				payloadEnd = pos + int64(boxSize)
			}
		}
		if truncatedBox && payloadEnd == 0 {
			break
		}
		payloadOff := pos + hdrLen
		payloadLen := payloadEnd - payloadOff
		if boxIdx == 1 {
			if boxType != [4]byte{'f', 't', 'y', 'p'} || payloadLen < 12 || (payloadLen-8)%4 != 0 || payloadLen > 1<<20 {
				return nil, formatErr("container", "second box must be ftyp")
			}
			if err := addMem(uint64(payloadLen), "container ftyp box"); err != nil {
				return nil, err
			}
			payload := make([]byte, payloadLen)
			if err := readExactAt(ctx, r, payload, payloadOff); err != nil {
				return nil, err
			}
			if !bytes.Equal(payload[:4], []byte("jxl ")) {
				return nil, formatErr("container", "second box must be ftyp")
			}
			minorVer = binary.BigEndian.Uint32(payload[4:8])
			if minorVer > 1 {
				return nil, unsupportedErr("container", "unsupported ftyp minor version")
			}
			res.minorVersion = minorVer
			hasCompatJXL := false
			var brands [][4]byte
			for off := 8; off < len(payload); off += 4 {
				var br [4]byte
				copy(br[:], payload[off:off+4])
				brands = append(brands, br)
				if br == [4]byte{'j', 'x', 'l', ' '} {
					hasCompatJXL = true
				}
			}
			if !hasCompatJXL {
				return nil, formatErr("container", "ftyp box missing jxl compatible brand")
			}
			res.compatBrands = brands
			pos = payloadEnd
			boxIdx++
			continue
		}
		if boxType == [4]byte{'J', 'X', 'L', ' '} || boxType == [4]byte{'f', 't', 'y', 'p'} {
			return nil, formatErr("container", "duplicate signature or ftyp box")
		}
		if boxType == [4]byte{'j', 'x', 'l', 'c'} {
			if hasJxlc || hasJxlp {
				return nil, formatErr("container", "duplicate or conflicting jxlc box")
			}
			if err := addMem(40, "container box index"); err != nil {
				return nil, err
			}
			hasJxlc = true
			orderedSegs = []csSegment{{csOff: 0, physOff: payloadOff, length: payloadLen}}
			totalCS = payloadLen
			res.boxes = append(res.boxes, Box{Type: boxType})
			res.boxOffsets = append(res.boxOffsets, pos)
			pos = payloadEnd
			boxIdx++
			continue
		}
		if boxType == [4]byte{'j', 'x', 'l', 'p'} {
			if allowPartial && truncatedBox && payloadLen < 4 {
				if len(orderedSegs) > 0 || len(partSegs) > 0 {
					break
				}
				return nil, formatErr("container", "truncated jxlp box")
			}
			if hasJxlc || payloadLen < 4 {
				return nil, formatErr("container", "invalid jxlp box")
			}
			if err := addMem(40, "container jxlp index"); err != nil {
				return nil, err
			}
			var idxBytes [4]byte
			if err := readExactAt(ctx, r, idxBytes[:], payloadOff); err != nil {
				return nil, err
			}
			hasJxlp = true
			idxRaw := binary.BigEndian.Uint32(idxBytes[:])
			isLast := (idxRaw & 0x80000000) != 0
			idx := idxRaw & 0x7fffffff
			if !isLast && idx == 0x7fffffff {
				return nil, formatErr("container", "jxlp index overflow")
			}
			if rawSize == 0 && !isLast && (minorVer == 0 || !jxlpEnded) && !allowPartial {
				return nil, formatErr("container", "unbounded jxlp box must be terminating")
			}
			seg := csSegment{physOff: payloadOff + 4, length: payloadLen - 4}
			if minorVer == 0 {
				if jxlpEnded || idx != expectedJxlpIdx {
					return nil, formatErr("container", "out-of-order jxlp index")
				}
				expectedJxlpIdx++
				seg.csOff = totalCS
				totalCS += seg.length
				orderedSegs = append(orderedSegs, seg)
				if isLast {
					jxlpEnded = true
				}
			} else {
				if partSegs == nil {
					partSegs = make(map[uint32]csSegment)
				}
				if _, dup := partSegs[idx]; dup {
					return nil, formatErr("container", "duplicate jxlp index")
				}
				if isLast {
					if jxlpEnded {
						return nil, formatErr("container", "duplicate terminating jxlp box")
					}
					jxlpEnded = true
					jxlpLastIdx = idx
				}
				partSegs[idx] = seg
			}
			res.boxes = append(res.boxes, Box{Type: boxType})
			res.boxOffsets = append(res.boxOffsets, pos)
			pos = payloadEnd
			boxIdx++
			continue
		}
		if err := addMem(uint64(payloadLen)+40, "container metadata box"); err != nil {
			return nil, err
		}
		payload := make([]byte, payloadLen)
		if payloadLen > 0 {
			if err := readExactAt(ctx, r, payload, payloadOff); err != nil {
				return nil, err
			}
		}
		effType := boxType
		effData := payload
		compressed := false
		if boxType == [4]byte{'b', 'r', 'o', 'b'} {
			if len(payload) < 4 {
				return nil, formatErr("container", "truncated brob box")
			}
			copy(effType[:], payload[:4])
			if isForbiddenBrobType(effType) {
				return nil, formatErr("container", "forbidden payload box type inside brob")
			}
			brobLimits := limits
			if limitActive(limits.MaxMemoryBytes) {
				if usedMem >= limits.MaxMemoryBytes {
					return nil, limitErr("memory", limits.MaxMemoryBytes, satAdd1(usedMem), "container payload exceeds memory limit")
				}
				brobLimits.MaxMemoryBytes = limits.MaxMemoryBytes - usedMem
			}
			dec, err := brotliDecompressCtx(ctx, payload[4:], brobLimits)
			if err != nil {
				return nil, err
			}
			if usedMem >= uint64(len(payload)) {
				usedMem -= uint64(len(payload))
			}
			if err := addMem(uint64(len(dec)), "container brob payload exceeds memory limit"); err != nil {
				return nil, err
			}
			effData = dec
			compressed = true
		}
		res.boxes = append(res.boxes, Box{
			Type:       effType,
			Compressed: compressed,
			Data:       effData,
		})
		res.boxOffsets = append(res.boxOffsets, pos)
		switch effType {
		case [4]byte{'j', 'x', 'l', 'l'}:
			if boxIdx != 2 || rawSize == 0 || res.hasJxll || hasJxlc || hasJxlp || len(effData) != 1 {
				return nil, formatErr("container", "invalid jxll box")
			}
			if effData[0] != 5 && effData[0] != 10 {
				return nil, unsupportedErr("container", "unsupported jxll level")
			}
			res.hasJxll = true
			res.level = effData[0]
		case [4]byte{'E', 'x', 'i', 'f'}:
			if len(effData) < 4 {
				return nil, formatErr("container", "truncated Exif box")
			}
			tiffOff := binary.BigEndian.Uint32(effData[:4])
			if uint64(tiffOff) > uint64(len(effData)-4) {
				return nil, formatErr("container", "Exif tiff_header_offset exceeds payload")
			}
			if len(res.exifs) == 0 {
				res.exifTIFFOffset = tiffOff
				res.exif = effData[4:]
			}
			res.exifs = append(res.exifs, effData[4:])
			res.exifOffsets = append(res.exifOffsets, tiffOff)
		case [4]byte{'x', 'm', 'l', ' '}:
			res.xml = append(res.xml, effData)
		case [4]byte{'j', 'u', 'm', 'b'}:
			res.jumbf = append(res.jumbf, effData)
		case [4]byte{'j', 'x', 'l', 'i'}:
			if seenJxli {
				return nil, formatErr("container", "duplicate jxli box")
			}
			seenJxli = true
			remLim := limits
			if limitActive(limits.MaxMemoryBytes) {
				if usedMem >= limits.MaxMemoryBytes {
					return nil, limitErr("memory", limits.MaxMemoryBytes, satAdd1(usedMem), "jxli frame index exceeds memory limit")
				}
				remLim.MaxMemoryBytes = limits.MaxMemoryBytes - usedMem
			}
			fi, err := parseFrameIndex(effData, remLim)
			if err != nil {
				return nil, err
			}
			if err := addMem(uint64(len(fi.Entries))*24, "jxli frame index exceeds memory limit"); err != nil {
				return nil, err
			}
			res.frameIndex = fi
		case [4]byte{'j', 'h', 'g', 'm'}:
			if seenJhgm {
				return nil, formatErr("container", "duplicate jhgm box")
			}
			seenJhgm = true
			remLim := limits
			if limitActive(limits.MaxMemoryBytes) {
				if usedMem >= limits.MaxMemoryBytes {
					return nil, limitErr("memory", limits.MaxMemoryBytes, satAdd1(usedMem), "jhgm gain map exceeds memory limit")
				}
				remLim.MaxMemoryBytes = limits.MaxMemoryBytes - usedMem
			}
			gm, err := parseGainMapCtx(ctx, effData, remLim)
			if err != nil {
				return nil, err
			}
			if err := addMem(uint64(len(gm.AltICC))+uint64(len(gm.Metadata))+uint64(len(gm.Codestream)), "jhgm gain map exceeds memory limit"); err != nil {
				return nil, err
			}
			res.gainMap = gm
		case [4]byte{'j', 'b', 'r', 'd'}:
			if seenJbrd {
				return nil, formatErr("container", "duplicate jbrd box")
			}
			seenJbrd = true
			res.jbrd = effData
		}
		pos = payloadEnd
		boxIdx++
	}
	if hasJxlp {
		if !jxlpEnded && !allowPartial {
			return nil, formatErr("container", "missing terminating jxlp box")
		}
		if minorVer != 0 {
			if jxlpEnded {
				if uint64(jxlpLastIdx)+1 != uint64(len(partSegs)) {
					return nil, formatErr("container", "non-contiguous jxlp indices")
				}
				for i := uint32(0); i <= jxlpLastIdx; i++ {
					seg, ok := partSegs[i]
					if !ok {
						return nil, formatErr("container", "missing jxlp index")
					}
					seg.csOff = totalCS
					totalCS += seg.length
					orderedSegs = append(orderedSegs, seg)
				}
			} else {
				for i := uint32(0); ; i++ {
					seg, ok := partSegs[i]
					if !ok {
						break
					}
					seg.csOff = totalCS
					totalCS += seg.length
					orderedSegs = append(orderedSegs, seg)
				}
			}
		}
	}
	if !hasJxlc && !hasJxlp {
		return nil, formatErr("container", "container missing codestream box")
	}
	res.source = newReaderAtCodestreamSource(r, orderedSegs, totalCS)
	return res, nil
}

// satAdd1 对无符号64位整数执行防回绕饱和加一
// 入参: v 输入无符号整数
// 返回: uint64 饱和加一后的结果
func satAdd1(v uint64) uint64 {
	if v == math.MaxUint64 {
		return math.MaxUint64
	}
	return v + 1
}

// Clone 返回Container的深拷贝副本，包含全部顶层盒、兼容品牌与brob原始透传记录
// 返回: *Container 深拷贝后的容器对象（接收者为nil时返回nil）
func (c *Container) Clone() *Container {
	if c == nil {
		return nil
	}
	cp := &Container{
		Level:        c.Level,
		MinorVersion: c.MinorVersion,
		explicitJxll: c.explicitJxll,
	}
	if len(c.compatBrands) > 0 {
		cp.compatBrands = append([][4]byte(nil), c.compatBrands...)
	}
	if len(c.Boxes) > 0 {
		cp.Boxes = make([]Box, len(c.Boxes))
		for i, b := range c.Boxes {
			cp.Boxes[i] = Box{
				Type:       b.Type,
				Compressed: b.Compressed,
				Data:       append([]byte(nil), b.Data...),
			}
		}
	}
	if len(c.rawBrobs) > 0 {
		cp.rawBrobs = make([]containerRawBrob, len(c.rawBrobs))
		for i, rb := range c.rawBrobs {
			cp.rawBrobs[i] = containerRawBrob{
				boxType:    rb.boxType,
				rawPayload: append([]byte(nil), rb.rawPayload...),
				plainLen:   rb.plainLen,
				plainSHA:   rb.plainSHA,
			}
		}
	}
	return cp
}

// SetCodestream 替换容器中的jxlc或全部jxlp码流盒为新的JXL裸码流，partialSize大于0时按分片写入jxlp盒
// 入参: codestream 完整JXL裸码流字节, partialSize 分片载荷字节数（0表示单jxlc盒）
// 返回: error 容器为空、码流签名非法或分片索引溢出时返回错误
func (c *Container) SetCodestream(codestream []byte, partialSize int) error {
	if c == nil {
		return formatErr("container", "nil container")
	}
	if detectFormat(codestream) != FormatCodestream {
		return formatErr("container", "input is not a bare JXL codestream")
	}
	if partialSize < 0 {
		return formatErr("container", "invalid partial codestream size")
	}
	c.RemoveBox([4]byte{'j', 'x', 'l', 'c'})
	c.RemoveBox([4]byte{'j', 'x', 'l', 'p'})
	if partialSize == 0 {
		c.AddBox(Box{
			Type: [4]byte{'j', 'x', 'l', 'c'},
			Data: codestream,
		})
		return nil
	}
	var idx uint32
	for pos := 0; pos < len(codestream); {
		if idx > 0x7fffffff {
			return formatErr("container", "jxlp index overflow")
		}
		end := min(pos+partialSize, len(codestream))
		chunk := codestream[pos:end]
		pos = end
		rawIdx := idx
		if pos >= len(codestream) {
			rawIdx |= 0x80000000
		} else if idx == 0x7fffffff {
			return formatErr("container", "jxlp index overflow")
		}
		payload := make([]byte, 4+len(chunk))
		binary.BigEndian.PutUint32(payload[:4], rawIdx)
		copy(payload[4:], chunk)
		c.AddBox(Box{
			Type: [4]byte{'j', 'x', 'l', 'p'},
			Data: payload,
		})
		idx++
	}
	return nil
}

// HasJPEGReconstruct 返回容器中是否包含用于无损重建JPEG的jbrd盒
// 返回: bool 是否包含jbrd盒
func (c *Container) HasJPEGReconstruct() bool {
	if c == nil {
		return false
	}
	for _, b := range c.Boxes {
		if b.Type == [4]byte{'j', 'b', 'r', 'd'} && len(b.Data) > 0 {
			return true
		}
	}
	return false
}

// XMPs 返回容器中全部XMP（xml ）元数据盒载荷的深拷贝列表
// 返回: [][]byte XMP数据副本切片列表
func (c *Container) XMPs() [][]byte {
	boxes := c.GetBoxes([4]byte{'x', 'm', 'l', ' '})
	if len(boxes) == 0 {
		return nil
	}
	out := make([][]byte, len(boxes))
	for i, b := range boxes {
		out[i] = b.Data
	}
	return out
}

// SetJUMBF 替换容器中的全部JUMBF（jumb）元数据盒为给定载荷列表
// 入参: items JUMBF载荷切片列表, compress 是否使用brob压缩封装
func (c *Container) SetJUMBF(items [][]byte, compress bool) {
	if c == nil {
		return
	}
	c.RemoveBox([4]byte{'j', 'u', 'm', 'b'})
	for _, item := range items {
		c.AddJUMBF(item, compress)
	}
}

// AddJUMBF 向容器末尾追加一个JUMBF（jumb）元数据盒
// 入参: data JUMBF原始载荷字节, compress 是否使用brob压缩封装
func (c *Container) AddJUMBF(data []byte, compress bool) {
	if c == nil {
		return
	}
	c.AddBox(Box{
		Type:       [4]byte{'j', 'u', 'm', 'b'},
		Compressed: compress,
		Data:       data,
	})
}

// NewDecoder 直接从内存中的Container对象构造JXL解码器，避免重新序列化完整容器字节
// 入参: ctx 用于取消控制的Context, opts 可选解码选项
// 返回: *Decoder 初始化完成的解码器实例, error 容器结构非法、取消或超限时返回错误
func (c *Container) NewDecoder(ctx context.Context, opts *DecodeOptions) (*Decoder, error) {
	if c == nil {
		return nil, formatErr("container", "nil container")
	}
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if c.Level != 0 && c.Level != 5 && c.Level != 10 {
		return nil, unsupportedErr("container", "unsupported jxll level")
	}
	if c.MinorVersion > 1 {
		return nil, unsupportedErr("container", "unsupported ftyp minor version")
	}
	var o DecodeOptions
	if opts != nil {
		o = *opts
	}
	if err := validateDecodeOptions(o); err != nil {
		return nil, err
	}
	lim := normalizeLimits(o.Limits)
	var estCS uint64
	var usedMem uint64
	addMem := func(n uint64, detail string) error {
		sum, carry := bits.Add64(usedMem, n, 0)
		if carry != 0 {
			sum = math.MaxUint64
		}
		usedMem = sum
		return checkLimitsMemory(lim, usedMem, detail)
	}
	for _, b := range c.Boxes {
		if b.Type == [4]byte{'J', 'X', 'L', ' '} || b.Type == [4]byte{'f', 't', 'y', 'p'} || b.Type == [4]byte{'j', 'x', 'l', 'l'} || b.Type == [4]byte{'b', 'r', 'o', 'b'} {
			return nil, formatErr("container", "reserved box type in container")
		}
		if b.Type == [4]byte{'j', 'x', 'l', 'c'} || b.Type == [4]byte{'j', 'x', 'l', 'p'} {
			next, carry := bits.Add64(estCS, uint64(len(b.Data)), 0)
			if carry != 0 {
				next = math.MaxUint64
			}
			estCS = next
			if err := checkLimitsInput(lim, estCS); err != nil {
				return nil, err
			}
		}
	}
	cs, err := c.Codestream()
	if err != nil {
		return nil, err
	}
	if err := checkLimitsInput(lim, uint64(len(cs))); err != nil {
		return nil, err
	}
	if err := addMem(uint64(len(cs)), "container codestream exceeds memory limit"); err != nil {
		return nil, err
	}
	pc := &parsedContainer{
		format:       FormatContainer,
		level:        c.Level,
		minorVersion: c.MinorVersion,
		compatBrands: append([][4]byte(nil), c.compatBrands...),
		hasJxll:      c.explicitJxll,
		codestream:   cs,
		source:       newMemoryCodestreamSource(cs),
	}
	if pc.level == 0 {
		pc.level = 5
	}
	var seenJxli, seenJhgm, seenJbrd bool
	for _, b := range c.Boxes {
		if b.Type == [4]byte{'j', 'x', 'l', 'c'} || b.Type == [4]byte{'j', 'x', 'l', 'p'} {
			pc.boxes = append(pc.boxes, Box{Type: b.Type, Compressed: b.Compressed})
			continue
		}
		if err := addMem(uint64(len(b.Data))+40, "container box exceeds memory limit"); err != nil {
			return nil, err
		}
		copied := append([]byte(nil), b.Data...)
		pc.boxes = append(pc.boxes, Box{
			Type:       b.Type,
			Compressed: b.Compressed,
			Data:       copied,
		})
		switch b.Type {
		case [4]byte{'E', 'x', 'i', 'f'}:
			if len(copied) < 4 {
				return nil, formatErr("container", "truncated Exif box")
			}
			tiffOff := binary.BigEndian.Uint32(copied[:4])
			if uint64(tiffOff) > uint64(len(copied)-4) {
				return nil, formatErr("container", "Exif tiff_header_offset exceeds payload")
			}
			if len(pc.exifs) == 0 {
				pc.exifTIFFOffset = tiffOff
				pc.exif = copied[4:]
			}
			pc.exifs = append(pc.exifs, copied[4:])
			pc.exifOffsets = append(pc.exifOffsets, tiffOff)
		case [4]byte{'x', 'm', 'l', ' '}:
			pc.xml = append(pc.xml, copied)
		case [4]byte{'j', 'u', 'm', 'b'}:
			pc.jumbf = append(pc.jumbf, copied)
		case [4]byte{'j', 'x', 'l', 'i'}:
			if seenJxli {
				return nil, formatErr("container", "duplicate jxli box")
			}
			seenJxli = true
			remLim := lim
			if limitActive(lim.MaxMemoryBytes) {
				if usedMem >= lim.MaxMemoryBytes {
					return nil, limitErr("memory", lim.MaxMemoryBytes, satAdd1(usedMem), "jxli frame index exceeds memory limit")
				}
				remLim.MaxMemoryBytes = lim.MaxMemoryBytes - usedMem
			}
			fi, perr := parseFrameIndex(copied, remLim)
			if perr != nil {
				return nil, perr
			}
			if err := addMem(uint64(len(fi.Entries))*24, "jxli frame index exceeds memory limit"); err != nil {
				return nil, err
			}
			pc.frameIndex = fi
		case [4]byte{'j', 'h', 'g', 'm'}:
			if seenJhgm {
				return nil, formatErr("container", "duplicate jhgm box")
			}
			seenJhgm = true
			remLim := lim
			if limitActive(lim.MaxMemoryBytes) {
				if usedMem >= lim.MaxMemoryBytes {
					return nil, limitErr("memory", lim.MaxMemoryBytes, satAdd1(usedMem), "jhgm gain map exceeds memory limit")
				}
				remLim.MaxMemoryBytes = lim.MaxMemoryBytes - usedMem
			}
			gm, perr := parseGainMapCtx(ctx, copied, remLim)
			if perr != nil {
				return nil, perr
			}
			if err := addMem(uint64(len(gm.AltICC))+uint64(len(gm.Metadata))+uint64(len(gm.Codestream)), "jhgm gain map exceeds memory limit"); err != nil {
				return nil, err
			}
			pc.gainMap = gm
		case [4]byte{'j', 'b', 'r', 'd'}:
			if seenJbrd {
				return nil, formatErr("container", "duplicate jbrd box")
			}
			seenJbrd = true
			pc.jbrd = copied
		}
	}
	return newDecoderFromParsed(ctx, pc, o)
}

// Codestream 按规范重组容器中的jxlc或jxlp分片并返回完整JXL裸码流副本
// 返回: []byte 重组后的JXL裸码流, error 码流盒缺失、冲突或分片索引非法时返回错误
func (c *Container) Codestream() ([]byte, error) {
	if c == nil {
		return nil, formatErr("container", "nil container")
	}
	var hasJxlc bool
	var hasJxlp bool
	var jxlcData []byte
	var jxlpEnded bool
	var expectedIdx uint32
	var jxlpBuf bytes.Buffer
	var jxlpParts map[uint32][]byte
	var jxlpLastIdx uint32
	for _, b := range c.Boxes {
		switch b.Type {
		case [4]byte{'j', 'x', 'l', 'c'}:
			if b.Compressed {
				return nil, formatErr("container", "compressed jxlc box is forbidden")
			}
			if hasJxlc || hasJxlp {
				return nil, formatErr("container", "duplicate or conflicting jxlc box")
			}
			hasJxlc = true
			jxlcData = b.Data
		case [4]byte{'j', 'x', 'l', 'p'}:
			if b.Compressed {
				return nil, formatErr("container", "compressed jxlp box is forbidden")
			}
			if hasJxlc || len(b.Data) < 4 {
				return nil, formatErr("container", "invalid jxlp box")
			}
			hasJxlp = true
			rawIdx := binary.BigEndian.Uint32(b.Data[:4])
			isLast := (rawIdx & 0x80000000) != 0
			idx := rawIdx & 0x7fffffff
			if !isLast && idx == 0x7fffffff {
				return nil, formatErr("container", "jxlp index overflow")
			}
			if c.MinorVersion == 0 {
				if jxlpEnded || idx != expectedIdx {
					return nil, formatErr("container", "out-of-order jxlp index")
				}
				expectedIdx++
				jxlpBuf.Write(b.Data[4:])
				if isLast {
					jxlpEnded = true
				}
			} else {
				if jxlpParts == nil {
					jxlpParts = make(map[uint32][]byte)
				}
				if _, dup := jxlpParts[idx]; dup {
					return nil, formatErr("container", "duplicate jxlp index")
				}
				if isLast {
					if jxlpEnded {
						return nil, formatErr("container", "duplicate terminating jxlp box")
					}
					jxlpEnded = true
					jxlpLastIdx = idx
				}
				jxlpParts[idx] = b.Data[4:]
			}
		}
	}
	if hasJxlc {
		return append([]byte(nil), jxlcData...), nil
	}
	if !hasJxlp {
		return nil, formatErr("container", "container missing codestream box")
	}
	if !jxlpEnded {
		return nil, formatErr("container", "missing terminating jxlp box")
	}
	if c.MinorVersion != 0 {
		if uint64(jxlpLastIdx)+1 != uint64(len(jxlpParts)) {
			return nil, formatErr("container", "non-contiguous jxlp indices")
		}
		for i := uint32(0); i <= jxlpLastIdx; i++ {
			part, ok := jxlpParts[i]
			if !ok {
				return nil, formatErr("container", "missing jxlp index")
			}
			jxlpBuf.Write(part)
		}
	}
	return append([]byte(nil), jxlpBuf.Bytes()...), nil
}

// SetBox 在容器中替换首个同类型盒（并清理后续同类型重复盒）或追加新盒
// 入参: box 待写入或替换的顶层盒（深拷贝Data切片）
func (c *Container) SetBox(box Box) {
	if c == nil {
		return
	}
	cp := Box{
		Type:       box.Type,
		Compressed: box.Compressed,
		Data:       append([]byte(nil), box.Data...),
	}
	replaced := false
	dst := c.Boxes[:0]
	var dstRaw []containerRawBrob
	hasRaw := len(c.rawBrobs) == len(c.Boxes)
	if hasRaw {
		dstRaw = make([]containerRawBrob, 0, len(c.Boxes)+1)
	}
	for i, b := range c.Boxes {
		if b.Type == box.Type {
			if !replaced {
				dst = append(dst, cp)
				if hasRaw {
					dstRaw = append(dstRaw, containerRawBrob{})
				}
				replaced = true
			}
			continue
		}
		dst = append(dst, b)
		if hasRaw {
			dstRaw = append(dstRaw, c.rawBrobs[i])
		}
	}
	if !replaced {
		dst = append(dst, cp)
		if hasRaw {
			dstRaw = append(dstRaw, containerRawBrob{})
		}
	}
	if len(dst) < len(c.Boxes) {
		clear(c.Boxes[len(dst):])
	}
	c.Boxes = dst
	c.rawBrobs = dstRaw
}

// RemoveBox 从容器中移除全部指定4字节类型的顶层盒
// 入参: boxType 待移除的4字节盒类型标识
func (c *Container) RemoveBox(boxType [4]byte) {
	if c == nil {
		return
	}
	dst := c.Boxes[:0]
	var dstRaw []containerRawBrob
	hasRaw := len(c.rawBrobs) == len(c.Boxes)
	if hasRaw {
		dstRaw = make([]containerRawBrob, 0, len(c.Boxes))
	}
	for i, b := range c.Boxes {
		if b.Type != boxType {
			dst = append(dst, b)
			if hasRaw {
				dstRaw = append(dstRaw, c.rawBrobs[i])
			}
		}
	}
	if len(dst) < len(c.Boxes) {
		clear(c.Boxes[len(dst):])
	}
	c.Boxes = dst
	c.rawBrobs = dstRaw
}

// SetExif 无损设置或替换容器中的Exif元数据盒，自动前置4字节大端TIFF头偏移
// 入参: exif 原始Exif载荷字节, tiffOffset TIFF头在exif中的起始字节偏移, compress 是否使用brob压缩封装
func (c *Container) SetExif(exif []byte, tiffOffset uint32, compress bool) {
	if c == nil {
		return
	}
	buf := make([]byte, 4+len(exif))
	binary.BigEndian.PutUint32(buf[:4], tiffOffset)
	copy(buf[4:], exif)
	c.SetBox(Box{
		Type:       [4]byte{'E', 'x', 'i', 'f'},
		Compressed: compress,
		Data:       buf,
	})
}

// SetXMP 无损设置或替换容器中的XMP（xml ）元数据盒
// 入参: xmp 原始XMP/XML载荷字节, compress 是否使用brob压缩封装
func (c *Container) SetXMP(xmp []byte, compress bool) {
	if c == nil {
		return
	}
	c.SetBox(Box{
		Type:       [4]byte{'x', 'm', 'l', ' '},
		Compressed: compress,
		Data:       xmp,
	})
}

// SetGainMap 无损编码并设置或替换容器中的ISO/IEC 18181-2 jhgm HDR增益图盒
// 入参: gm 待封装的HDR增益图结构
// 返回: error 增益图校验或编码失败时返回错误
func (c *Container) SetGainMap(gm *GainMap) error {
	if c == nil {
		return formatErr("container", "nil container")
	}
	payload, err := encodeGainMap(gm)
	if err != nil {
		return err
	}
	c.SetBox(Box{
		Type: [4]byte{'j', 'h', 'g', 'm'},
		Data: payload,
	})
	return nil
}

// AddBox 向容器末尾追加一个顶层盒而不替换已有同类型盒
// 入参: box 待追加的顶层盒（深拷贝Data切片）
func (c *Container) AddBox(box Box) {
	if c == nil {
		return
	}
	hasRaw := len(c.rawBrobs) == len(c.Boxes)
	c.Boxes = append(c.Boxes, Box{
		Type:       box.Type,
		Compressed: box.Compressed,
		Data:       append([]byte(nil), box.Data...),
	})
	if hasRaw {
		c.rawBrobs = append(c.rawBrobs, containerRawBrob{})
	}
}

// GetBox 查找并返回容器中首个指定4字节类型的顶层盒深拷贝
// 入参: boxType 待查找的4字节盒类型标识
// 返回: Box 匹配的顶层盒副本, bool 是否找到匹配盒
func (c *Container) GetBox(boxType [4]byte) (Box, bool) {
	if c == nil {
		return Box{}, false
	}
	for _, b := range c.Boxes {
		if b.Type == boxType {
			return Box{
				Type:       b.Type,
				Compressed: b.Compressed,
				Data:       append([]byte(nil), b.Data...),
			}, true
		}
	}
	return Box{}, false
}

// GetBoxes 查找并返回容器中全部指定4字节类型的顶层盒深拷贝列表
// 入参: boxType 待查找的4字节盒类型标识
// 返回: []Box 全部匹配的顶层盒副本切片
func (c *Container) GetBoxes(boxType [4]byte) []Box {
	if c == nil {
		return nil
	}
	var out []Box
	for _, b := range c.Boxes {
		if b.Type == boxType {
			out = append(out, Box{
				Type:       b.Type,
				Compressed: b.Compressed,
				Data:       append([]byte(nil), b.Data...),
			})
		}
	}
	return out
}

// Exif 解析并返回容器中首个合法Exif盒的原始载荷（去除4字节偏移前缀）及TIFF头偏移
// 返回: []byte Exif载荷副本, uint32 TIFF头起始偏移, bool 是否存在合法Exif盒
func (c *Container) Exif() ([]byte, uint32, bool) {
	if c == nil {
		return nil, 0, false
	}
	for _, b := range c.Boxes {
		if b.Type != [4]byte{'E', 'x', 'i', 'f'} || len(b.Data) < 4 {
			continue
		}
		tiffOff := binary.BigEndian.Uint32(b.Data[:4])
		if uint64(tiffOff) > uint64(len(b.Data)-4) {
			continue
		}
		return append([]byte(nil), b.Data[4:]...), tiffOff, true
	}
	return nil, 0, false
}

// XMP 返回容器中首个XMP（xml ）元数据盒载荷的深拷贝
// 返回: []byte XMP数据副本, bool 是否存在XMP盒
func (c *Container) XMP() ([]byte, bool) {
	b, ok := c.GetBox([4]byte{'x', 'm', 'l', ' '})
	if !ok {
		return nil, false
	}
	return b.Data, true
}

// JUMBF 返回容器中全部JUMBF（jumb）元数据盒载荷的深拷贝列表
// 返回: [][]byte JUMBF载荷切片列表
func (c *Container) JUMBF() [][]byte {
	boxes := c.GetBoxes([4]byte{'j', 'u', 'm', 'b'})
	if len(boxes) == 0 {
		return nil
	}
	out := make([][]byte, len(boxes))
	for i, b := range boxes {
		out[i] = b.Data
	}
	return out
}

// GainMap 解析并返回容器中的ISO/IEC 18181-2 jhgm HDR增益图盒，无该盒时返回nil
// 返回: *GainMap 解析后的增益图结构, error jhgm载荷非法时返回错误
func (c *Container) GainMap() (*GainMap, error) {
	b, ok := c.GetBox([4]byte{'j', 'h', 'g', 'm'})
	if !ok {
		return nil, nil
	}
	return parseGainMap(b.Data, Limits{})
}

// FrameIndex 解析并返回容器中的jxli动画帧索引盒，无该盒时返回nil
// 返回: *FrameIndex 解析后的帧索引结构, error jxli载荷非法时返回错误
func (c *Container) FrameIndex() (*FrameIndex, error) {
	b, ok := c.GetBox([4]byte{'j', 'x', 'l', 'i'})
	if !ok {
		return nil, nil
	}
	return parseFrameIndex(b.Data, Limits{})
}

// WriteTo 按ISOBMFF JXL容器规范无损序列化全部顶层盒并写入w，实现io.WriterTo接口
// 入参: w 输出写入器
// 返回: int64 写入的总字节数, error 容器结构非法、压缩或写入错误
func (c *Container) WriteTo(w io.Writer) (int64, error) {
	if c == nil || w == nil {
		return 0, formatErr("container", "nil container or writer")
	}
	if c.Level != 0 && c.Level != 5 && c.Level != 10 {
		return 0, unsupportedErr("container", "unsupported jxll level")
	}
	if c.MinorVersion > 1 {
		return 0, unsupportedErr("container", "unsupported ftyp minor version")
	}
	csHead, err := c.validateCodestreamAndHead()
	if err != nil {
		return 0, err
	}
	outLevel := c.Level
	resolved, rerr := resolveCodestreamLevelFull(csHead, c.Level)
	if rerr != nil {
		return 0, rerr
	}
	if c.Level == 0 {
		outLevel = resolved
	}
	est := uint64(64)
	for i, b := range c.Boxes {
		add := uint64(len(b.Data)) + 16
		if b.Compressed && i < len(c.rawBrobs) && len(c.rawBrobs[i].rawPayload) > 0 {
			add = uint64(len(c.rawBrobs[i].rawPayload)) + 16
		}
		if est > math.MaxInt-add {
			est = 256
			break
		}
		est += add
	}
	out := make([]byte, 0, int(est))
	out = append(out, jxlContainerSig...)
	if c.MinorVersion == 0 && len(c.compatBrands) == 0 {
		out = append(out, jxlFtypBox...)
	} else {
		brands := c.compatBrands
		hasJXLBrand := false
		for _, br := range brands {
			if br == [4]byte{'j', 'x', 'l', ' '} {
				hasJXLBrand = true
				break
			}
		}
		if !hasJXLBrand {
			brands = append([][4]byte{{'j', 'x', 'l', ' '}}, brands...)
		}
		ftypPayload := make([]byte, 8+len(brands)*4)
		copy(ftypPayload[:4], "jxl ")
		binary.BigEndian.PutUint32(ftypPayload[4:8], c.MinorVersion)
		for i, br := range brands {
			copy(ftypPayload[8+i*4:12+i*4], br[:])
		}
		out = appendBox(out, [4]byte{'f', 't', 'y', 'p'}, ftypPayload)
	}
	if outLevel == 10 || (outLevel == 5 && c.explicitJxll) {
		out = appendBox(out, [4]byte{'j', 'x', 'l', 'l'}, []byte{outLevel})
	}
	var seenJxli, seenJhgm, seenJbrd bool
	for i, b := range c.Boxes {
		if b.Type == [4]byte{'J', 'X', 'L', ' '} || b.Type == [4]byte{'f', 't', 'y', 'p'} ||
			b.Type == [4]byte{'j', 'x', 'l', 'l'} || b.Type == [4]byte{'b', 'r', 'o', 'b'} {
			return 0, formatErr("container", "reserved box type not allowed in Container.Boxes")
		}
		switch b.Type {
		case [4]byte{'E', 'x', 'i', 'f'}:
			if len(b.Data) < 4 || uint64(binary.BigEndian.Uint32(b.Data[:4])) > uint64(len(b.Data)-4) {
				return 0, formatErr("container", "invalid Exif box payload or tiff_header_offset")
			}
		case [4]byte{'j', 'x', 'l', 'i'}:
			if seenJxli {
				return 0, formatErr("container", "duplicate jxli box")
			}
			seenJxli = true
		case [4]byte{'j', 'h', 'g', 'm'}:
			if seenJhgm {
				return 0, formatErr("container", "duplicate jhgm box")
			}
			seenJhgm = true
		case [4]byte{'j', 'b', 'r', 'd'}:
			if seenJbrd {
				return 0, formatErr("container", "duplicate jbrd box")
			}
			seenJbrd = true
		}
		if b.Compressed && i < len(c.rawBrobs) && len(c.rawBrobs[i].rawPayload) > 0 &&
			c.rawBrobs[i].boxType == b.Type && len(b.Data) == c.rawBrobs[i].plainLen && sha256.Sum256(b.Data) == c.rawBrobs[i].plainSHA {
			out = appendBox(out, [4]byte{'b', 'r', 'o', 'b'}, c.rawBrobs[i].rawPayload)
			continue
		}
		var err error
		out, err = appendMaybeCompressedBox(out, b.Type, b.Data, b.Compressed, 0)
		if err != nil {
			return 0, err
		}
	}
	n, err := w.Write(out)
	return int64(n), err
}

// validateCodestreamAndHead 单次遍历校验容器中jxlc或jxlp码流盒的存在性、唯一性与分片索引连续性，并零拷贝或按序提取用于解析码流头的字节切片
// 返回: []byte 码流字节切片, error 码流盒缺失、冲突或分片索引非法时返回错误
func (c *Container) validateCodestreamAndHead() ([]byte, error) {
	var hasJxlc bool
	var hasJxlp bool
	var jxlpEnded bool
	var expectedIdx uint32
	var jxlcData []byte
	var jxlpParts map[uint32][]byte
	var jxlpOrdered [][]byte
	var jxlpLastIdx uint32
	for _, b := range c.Boxes {
		switch b.Type {
		case [4]byte{'j', 'x', 'l', 'c'}:
			if b.Compressed {
				return nil, formatErr("container", "compressed jxlc box is forbidden")
			}
			if hasJxlc || hasJxlp {
				return nil, formatErr("container", "duplicate or conflicting jxlc box")
			}
			hasJxlc = true
			jxlcData = b.Data
		case [4]byte{'j', 'x', 'l', 'p'}:
			if b.Compressed {
				return nil, formatErr("container", "compressed jxlp box is forbidden")
			}
			if hasJxlc || len(b.Data) < 4 {
				return nil, formatErr("container", "invalid jxlp box")
			}
			hasJxlp = true
			rawIdx := binary.BigEndian.Uint32(b.Data[:4])
			isLast := (rawIdx & 0x80000000) != 0
			idx := rawIdx & 0x7fffffff
			if !isLast && idx == 0x7fffffff {
				return nil, formatErr("container", "jxlp index overflow")
			}
			if c.MinorVersion == 0 {
				if jxlpEnded || idx != expectedIdx {
					return nil, formatErr("container", "out-of-order jxlp index")
				}
				expectedIdx++
				if isLast {
					jxlpEnded = true
				}
				jxlpOrdered = append(jxlpOrdered, b.Data[4:])
			} else {
				if jxlpParts == nil {
					jxlpParts = make(map[uint32][]byte)
				}
				if _, dup := jxlpParts[idx]; dup {
					return nil, formatErr("container", "duplicate jxlp index")
				}
				if isLast {
					if jxlpEnded {
						return nil, formatErr("container", "duplicate terminating jxlp box")
					}
					jxlpEnded = true
					jxlpLastIdx = idx
				}
				jxlpParts[idx] = b.Data[4:]
			}
		}
	}
	if hasJxlc {
		return jxlcData, nil
	}
	if !hasJxlp {
		return nil, formatErr("container", "container missing codestream box")
	}
	if !jxlpEnded {
		return nil, formatErr("container", "missing terminating jxlp box")
	}
	if c.MinorVersion == 0 {
		if len(jxlpOrdered) == 1 {
			return jxlpOrdered[0], nil
		}
		var total int
		for _, p := range jxlpOrdered {
			total += len(p)
		}
		buf := make([]byte, 0, total)
		for _, p := range jxlpOrdered {
			buf = append(buf, p...)
		}
		return buf, nil
	}
	if uint64(jxlpLastIdx)+1 != uint64(len(jxlpParts)) {
		return nil, formatErr("container", "non-contiguous jxlp indices")
	}
	var total int
	for i := uint32(0); i <= jxlpLastIdx; i++ {
		part, ok := jxlpParts[i]
		if !ok {
			return nil, formatErr("container", "missing jxlp index")
		}
		total += len(part)
	}
	if jxlpLastIdx == 0 {
		return jxlpParts[0], nil
	}
	buf := make([]byte, 0, total)
	for i := uint32(0); i <= jxlpLastIdx; i++ {
		buf = append(buf, jxlpParts[i]...)
	}
	return buf, nil
}

// length 返回逻辑码流总字节长度
// 返回: int64 码流总长度
func (s *codestreamSource) length() int64 {
	if s == nil {
		return 0
	}
	return s.total
}

// readRange 读取逻辑偏移off起长度为n字节的码流区间，内存源零拷贝返回子切片，ReaderAt源按分段精确拉取
// 入参: ctx 用于取消控制的Context, off 逻辑起始偏移, n 请求读取字节数, limits 资源上限配置
// 返回: []byte 读取得到的字节切片, error 取消、超限、越界或I/O错误
func (s *codestreamSource) readRange(ctx context.Context, off, n int64, limits Limits) ([]byte, error) {
	if s == nil || off < 0 || n < 0 || off > s.total || n > s.total-off {
		return nil, formatErr("container", "codestream range out of bounds")
	}
	if n == 0 {
		return nil, nil
	}
	if s.data != nil {
		return s.data[off : off+n], nil
	}
	if err := checkLimitsMemory(limits, uint64(n), "codestream range buffer"); err != nil {
		return nil, err
	}
	out := make([]byte, n)
	lo, hi := 0, len(s.segs)-1
	segIdx := 0
	for lo <= hi {
		mid := lo + (hi-lo)/2
		seg := s.segs[mid]
		if off < seg.csOff {
			hi = mid - 1
		} else if off >= seg.csOff+seg.length {
			lo = mid + 1
		} else {
			segIdx = mid
			break
		}
	}
	written := int64(0)
	curOff := off
	for written < n && segIdx < len(s.segs) {
		seg := s.segs[segIdx]
		delta := curOff - seg.csOff
		avail := seg.length - delta
		take := min(avail, n-written)
		if take > 0 {
			if err := readExactAt(ctx, s.ra, out[written:written+take], seg.physOff+delta); err != nil {
				return nil, err
			}
			written += take
			curOff += take
		}
		segIdx++
	}
	if written < n {
		return nil, formatErr("container", "truncated codestream segment")
	}
	return out, nil
}

// readUpTo 读取逻辑偏移off起最多maxLen字节的码流前缀，自动截断至码流末尾
// 入参: ctx 用于取消控制的Context, off 逻辑起始偏移, maxLen 最大读取字节数, limits 资源上限配置
// 返回: []byte 读取得到的字节切片, error 取消、超限或I/O错误
func (s *codestreamSource) readUpTo(ctx context.Context, off, maxLen int64, limits Limits) ([]byte, error) {
	if s == nil || off < 0 || off > s.total {
		return nil, formatErr("container", "codestream offset out of bounds")
	}
	rem := s.total - off
	if rem == 0 || maxLen <= 0 {
		return nil, nil
	}
	if maxLen > rem {
		maxLen = rem
	}
	return s.readRange(ctx, off, maxLen, limits)
}

// materialize 返回从逻辑偏移off起至末尾的完整连续码流字节切片，内存源零拷贝返回
// 入参: ctx 用于取消控制的Context, off 逻辑起始偏移, limits 资源上限配置
// 返回: []byte 连续码流字节切片, error 取消、超限或I/O错误
func (s *codestreamSource) materialize(ctx context.Context, off int64, limits Limits) ([]byte, error) {
	if s == nil || off < 0 || off > s.total {
		return nil, formatErr("container", "codestream offset out of bounds")
	}
	return s.readRange(ctx, off, s.total-off, limits)
}
