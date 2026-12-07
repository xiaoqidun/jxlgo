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
	"encoding/binary"
	"errors"
	"io"
	"math"
	"math/bits"

	"github.com/andybalholm/brotli"
)

// jxlCodestreamSig、jxlContainerSig与jxlFtypBox保存JXL裸码流签名、ISOBMFF容器签名及固定ftyp盒字节
var (
	jxlCodestreamSig = []byte{0xff, 0x0a}
	jxlContainerSig  = []byte{0x00, 0x00, 0x00, 0x0c, 'J', 'X', 'L', ' ', 0x0d, 0x0a, 0x87, 0x0a}
	jxlFtypBox       = []byte{0x00, 0x00, 0x00, 0x14, 'f', 't', 'y', 'p', 'j', 'x', 'l', ' ', 0x00, 0x00, 0x00, 0x00, 'j', 'x', 'l', ' '}
)

// Container 表示可无损编辑与重组的ISOBMFF JXL容器结构
// Level指定容器档次（0或5省略jxll盒，10写入jxll盒），MinorVersion为ftyp次版本号，Boxes按顺序保存除签名、ftyp与jxll外的全部顶层盒
type Container struct {
	Level        uint8
	MinorVersion uint32
	Boxes        []Box
}

// parsedContainer 保存解析后的JXL容器或裸码流元数据、原始盒列表与拼接后的主码流
type parsedContainer struct {
	format         Format
	level          uint8
	minorVersion   uint32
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
}

// ReadContainer 从r读取JXL容器或裸码流并构造可无损编辑的Container结构
// 入参: r 输入字节流读取器, limits 可选资源上限配置
// 返回: *Container 解析后的容器对象, error 读取、超限或容器结构错误
func ReadContainer(r io.Reader, limits *Limits) (*Container, error) {
	if r == nil {
		return nil, formatErr("container", "nil reader")
	}
	var lim Limits
	if limits != nil {
		lim = *limits
	}
	data, err := readAllWithLimit(r, lim.MaxInputBytes)
	if err != nil {
		return nil, err
	}
	pc, err := parseContainerOrCodestream(data, lim, false)
	if err != nil {
		return nil, err
	}
	if pc.format == FormatCodestream {
		return &Container{
			Level: 5,
			Boxes: []Box{{
				Type: [4]byte{'j', 'x', 'l', 'c'},
				Data: append([]byte(nil), pc.codestream...),
			}},
		}, nil
	}
	boxes := make([]Box, 0, len(pc.boxes))
	for _, b := range pc.boxes {
		if b.Type == [4]byte{'j', 'x', 'l', 'l'} {
			continue
		}
		boxes = append(boxes, Box{
			Type:       b.Type,
			Compressed: b.Compressed,
			Data:       append([]byte(nil), b.Data...),
		})
	}
	return &Container{
		Level:        pc.level,
		MinorVersion: pc.minorVersion,
		Boxes:        boxes,
	}, nil
}

// WrapCodestream 将JXL裸码流与附加容器盒无损封装为ISOBMFF JXL容器并写入w
// 入参: w 输出写入器, codestream 完整JXL裸码流字节, boxes 可选附加顶层盒列表, partialSize 大于0时按该分片大小切分为jxlp盒
// 返回: error 码流签名非法、盒型冲突、压缩或写入错误
func WrapCodestream(w io.Writer, codestream []byte, boxes []Box, partialSize int) error {
	if w == nil {
		return formatErr("container", "nil writer")
	}
	if detectFormat(codestream) != FormatCodestream {
		return formatErr("container", "input is not a bare JXL codestream")
	}
	level := uint8(5)
	var preBoxes []Box
	var postBoxes []Box
	for _, b := range boxes {
		if b.Type == [4]byte{'j', 'x', 'l', 'l'} {
			if len(b.Data) != 1 || (b.Data[0] != 5 && b.Data[0] != 10) {
				return formatErr("container", "invalid jxll box")
			}
			level = b.Data[0]
			continue
		}
		if b.Type == [4]byte{'J', 'X', 'L', ' '} || b.Type == [4]byte{'f', 't', 'y', 'p'} ||
			b.Type == [4]byte{'j', 'x', 'l', 'c'} || b.Type == [4]byte{'j', 'x', 'l', 'p'} ||
			b.Type == [4]byte{'b', 'r', 'o', 'b'} {
			return formatErr("container", "reserved box type not allowed in WrapCodestream")
		}
		if b.Type == [4]byte{'j', 'x', 'l', 'i'} || b.Type == [4]byte{'j', 'b', 'r', 'd'} {
			preBoxes = append(preBoxes, b)
		} else {
			postBoxes = append(postBoxes, b)
		}
	}
	out := make([]byte, 0, len(codestream)+128)
	out = append(out, jxlContainerSig...)
	out = append(out, jxlFtypBox...)
	if level != 5 {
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
		for pos := 0; pos < len(codestream) || idx == 0; {
			end := min(pos+partialSize, len(codestream))
			chunk := codestream[pos:end]
			pos = end
			rawIdx := idx
			if pos >= len(codestream) {
				rawIdx |= 0x80000000
			}
			payload := make([]byte, 4+len(chunk))
			binary.BigEndian.PutUint32(payload[:4], rawIdx)
			copy(payload[4:], chunk)
			out = appendBox(out, [4]byte{'j', 'x', 'l', 'p'}, payload)
			idx++
			if pos >= len(codestream) {
				break
			}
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
	_, err := w.Write(out)
	return err
}

// UnwrapCodestream 从JXL容器或裸码流中无损提取纯JXL裸码流字节，不触发像素解码
// 入参: r 输入字节流读取器, limits 可选资源上限配置
// 返回: []byte 提取出的JXL裸码流副本, error 读取、超限或格式错误
func UnwrapCodestream(r io.Reader, limits *Limits) ([]byte, error) {
	if r == nil {
		return nil, formatErr("container", "nil reader")
	}
	var lim Limits
	if limits != nil {
		lim = *limits
	}
	data, err := readAllWithLimit(r, lim.MaxInputBytes)
	if err != nil {
		return nil, err
	}
	pc, err := parseContainerOrCodestream(data, lim, false)
	if err != nil {
		return nil, err
	}
	return append([]byte(nil), pc.codestream...), nil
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
			if hasJxlc || hasJxlp {
				return nil, formatErr("container", "duplicate or conflicting jxlc box")
			}
			hasJxlc = true
			jxlcData = b.Data
		case [4]byte{'j', 'x', 'l', 'p'}:
			if hasJxlc || len(b.Data) < 4 {
				return nil, formatErr("container", "invalid jxlp box")
			}
			hasJxlp = true
			rawIdx := binary.BigEndian.Uint32(b.Data[:4])
			isLast := (rawIdx & 0x80000000) != 0
			idx := rawIdx & 0x7fffffff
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
	for _, b := range c.Boxes {
		if b.Type == box.Type {
			if !replaced {
				dst = append(dst, cp)
				replaced = true
			}
			continue
		}
		dst = append(dst, b)
	}
	if !replaced {
		dst = append(dst, cp)
	}
	c.Boxes = dst
}

// RemoveBox 从容器中移除全部指定4字节类型的顶层盒
// 入参: boxType 待移除的4字节盒类型标识
func (c *Container) RemoveBox(boxType [4]byte) {
	if c == nil {
		return
	}
	dst := c.Boxes[:0]
	for _, b := range c.Boxes {
		if b.Type != boxType {
			dst = append(dst, b)
		}
	}
	c.Boxes = dst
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
	if _, err := c.Codestream(); err != nil {
		return 0, err
	}
	out := make([]byte, 0, 256)
	out = append(out, jxlContainerSig...)
	if c.MinorVersion == 0 {
		out = append(out, jxlFtypBox...)
	} else {
		var ftyp [20]byte
		copy(ftyp[:], jxlFtypBox)
		binary.BigEndian.PutUint32(ftyp[12:16], c.MinorVersion)
		out = append(out, ftyp[:]...)
	}
	if c.Level == 10 {
		out = appendBox(out, [4]byte{'j', 'x', 'l', 'l'}, []byte{10})
	}
	for _, b := range c.Boxes {
		if b.Type == [4]byte{'J', 'X', 'L', ' '} || b.Type == [4]byte{'f', 't', 'y', 'p'} ||
			b.Type == [4]byte{'j', 'x', 'l', 'l'} || b.Type == [4]byte{'b', 'r', 'o', 'b'} {
			return 0, formatErr("container", "reserved box type not allowed in Container.Boxes")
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
		}, nil
	case FormatContainer:
		return parseContainer(data, limits, allowPartial)
	default:
		return nil, formatErr("container", "unrecognized JXL signature")
	}
}

// parseContainer 解析ISOBMFF JXL容器中的全部顶层盒、brob压缩盒及jxlc/jxlp码流载荷
// 入参: data 容器原始字节数据, limits 资源上限配置, allowPartial 是否允许截断或不完整容器
// 返回: *parsedContainer 容器解析结果, error 盒结构非法、重复或内存超限时返回错误
func parseContainer(data []byte, limits Limits, allowPartial bool) (*parsedContainer, error) {
	if len(data) < len(jxlContainerSig)+len(jxlFtypBox) {
		return nil, formatErr("container", "truncated JXL container")
	}
	if !bytes.Equal(data[:len(jxlContainerSig)], jxlContainerSig) {
		return nil, formatErr("container", "invalid JXL signature box")
	}
	res := &parsedContainer{
		format: FormatContainer,
		level:  5,
	}
	pos := 0
	boxIdx := 0
	var hasJxlc bool
	var hasJxlp bool
	var jxlpEnded bool
	var expectedJxlpIdx uint32
	var jxlpBuf bytes.Buffer
	var jxlpParts map[uint32][]byte
	var jxlpLastIdx uint32
	var minorVer uint32
	var seenJxll bool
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
		if boxIdx == 0 {
			if boxType != [4]byte{'J', 'X', 'L', ' '} || len(payload) != 4 {
				return nil, formatErr("container", "first box must be JXL signature")
			}
		} else if boxIdx == 1 {
			if boxType != [4]byte{'f', 't', 'y', 'p'} || len(payload) < 12 || (len(payload)-8)%4 != 0 || !bytes.Equal(payload[:4], []byte("jxl ")) {
				return nil, formatErr("container", "second box must be ftyp")
			}
			minorVer = binary.BigEndian.Uint32(payload[4:8])
			res.minorVersion = minorVer
			hasCompatJXL := false
			for off := 8; off < len(payload); off += 4 {
				if bytes.Equal(payload[off:off+4], []byte("jxl ")) {
					hasCompatJXL = true
					break
				}
			}
			if !hasCompatJXL {
				return nil, formatErr("container", "ftyp box missing jxl compatible brand")
			}
		} else {
			if boxType == [4]byte{'J', 'X', 'L', ' '} || boxType == [4]byte{'f', 't', 'y', 'p'} {
				return nil, formatErr("container", "duplicate signature or ftyp box")
			}
			effType := boxType
			effData := payload
			compressed := false
			if boxType == [4]byte{'b', 'r', 'o', 'b'} {
				if len(payload) < 4 {
					if allowPartial && hasPartialCS() {
						break
					}
					return nil, formatErr("container", "truncated brob box")
				}
				copy(effType[:], payload[:4])
				if isForbiddenBrobType(effType) {
					return nil, formatErr("container", "forbidden payload box type inside brob")
				}
				brobLimits := limits
				if limits.MaxMemoryBytes > 0 {
					if usedMem >= limits.MaxMemoryBytes {
						return nil, limitErr("memory", limits.MaxMemoryBytes, usedMem+1, "container payload exceeds memory limit")
					}
					brobLimits.MaxMemoryBytes = limits.MaxMemoryBytes - usedMem
				}
				dec, err := brotliDecompress(payload[4:], brobLimits)
				if err != nil {
					if allowPartial && hasPartialCS() {
						break
					}
					return nil, err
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
			res.boxOffsets = append(res.boxOffsets, int64(pos))
			switch effType {
			case [4]byte{'j', 'x', 'l', 'l'}:
				if boxIdx != 2 || seenJxll || len(effData) != 1 {
					return nil, formatErr("container", "invalid jxll box")
				}
				if effData[0] != 5 && effData[0] != 10 {
					return nil, unsupportedErr("container", "unsupported jxll level")
				}
				seenJxll = true
				res.level = effData[0]
			case [4]byte{'j', 'x', 'l', 'c'}:
				if hasJxlc || hasJxlp {
					return nil, formatErr("container", "duplicate or conflicting jxlc box")
				}
				hasJxlc = true
				res.codestream = effData
			case [4]byte{'j', 'x', 'l', 'p'}:
				if allowPartial && truncatedBox && len(effData) < 4 && (jxlpBuf.Len() > 0 || len(jxlpParts) > 0) {
					break
				}
				if hasJxlc || len(effData) < 4 {
					return nil, formatErr("container", "invalid jxlp box")
				}
				hasJxlp = true
				idxRaw := binary.BigEndian.Uint32(effData[:4])
				isLast := (idxRaw & 0x80000000) != 0
				idx := idxRaw & 0x7fffffff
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
				fi, err := parseFrameIndex(effData)
				if err != nil {
					return nil, err
				}
				res.frameIndex = fi
			case [4]byte{'j', 'h', 'g', 'm'}:
				if seenJhgm {
					return nil, formatErr("container", "duplicate jhgm box")
				}
				seenJhgm = true
				gm, err := parseGainMap(effData, limits)
				if err != nil {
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
					part, ok := jxlpParts[i]
					if !ok {
						return nil, formatErr("container", "missing jxlp index")
					}
					jxlpBuf.Write(part)
				}
			} else {
				for i := uint32(0); ; i++ {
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
	return res, nil
}

// readCodestreamHeaderStreaming 仅从流中按需读取最小前缀字节并解析JXL码流头，避免读取完整图像载荷
// 入参: r 输入字节流读取器, limits 输入与资源上限配置
// 返回: *codestreamHeader 解析得到的码流头, error 读取、超限或格式错误
func readCodestreamHeaderStreaming(r io.Reader, limits Limits) (*codestreamHeader, error) {
	if r == nil {
		return nil, formatErr("decoder", "nil reader")
	}
	var totalRead uint64
	readExact := func(buf []byte) (int, error) {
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
		return nil, err
	}
	shouldStopOnParseErr := func(br *bitReader, perr error) bool {
		if errors.Is(perr, ErrLimit) || errors.Is(perr, ErrUnsupported) {
			return true
		}
		if br.overrun > 0 || br.remainingBits() <= 64 {
			return false
		}
		var fe *FormatError
		if errors.As(perr, &fe) {
			if fe.Detail == "unexpected end of bitstream" || fe.Op == "icc" || fe.Op == "entropy" {
				return false
			}
		}
		return true
	}
	head := sig[:nSig]
	if len(head) >= 2 && bytes.Equal(head[:2], jxlCodestreamSig) {
		cs := append([]byte(nil), head...)
		chunkSize := 4096
		for {
			br := newBitReader(cs)
			hdr, perr := readCodestreamHeader(br, limits)
			if perr == nil {
				return hdr, nil
			}
			if err == io.EOF || err == io.ErrUnexpectedEOF || shouldStopOnParseErr(br, perr) {
				return nil, perr
			}
			chunk := make([]byte, chunkSize)
			nr, rerr := r.Read(chunk)
			if nr > 0 {
				totalRead += uint64(nr)
				if limErr := checkLimitsInput(limits, totalRead); limErr != nil {
					return nil, limErr
				}
				if memErr := checkLimitsMemory(limits, uint64(len(cs))+uint64(nr), "streaming header buffer"); memErr != nil {
					return nil, memErr
				}
				cs = append(cs, chunk[:nr]...)
				if chunkSize < 256*1024 {
					chunkSize *= 2
				}
			}
			if rerr == io.EOF {
				err = io.EOF
				if nr == 0 {
					return nil, perr
				}
			} else if rerr != nil {
				return nil, rerr
			}
		}
	}
	if len(head) < len(jxlContainerSig) || !bytes.Equal(head, jxlContainerSig) {
		return nil, formatErr("container", "unrecognized JXL signature")
	}
	boxIdx := 1
	var csBuf []byte
	var minorVer uint32
	var hasJxlc bool
	var hasJxlp bool
	var jxlpEnded bool
	var expectedJxlpIdx uint32
	var jxlpParts map[uint32][]byte
	var jxlpLastIdx uint32
	var jxlpBuffered uint64
	chunkSize := 4096
	for {
		var bh [8]byte
		_, herr := readExact(bh[:])
		if herr == io.EOF {
			return nil, formatErr("container", "container missing codestream box")
		}
		if herr != nil {
			if herr == io.ErrUnexpectedEOF {
				return nil, formatErr("container", "truncated box header")
			}
			return nil, herr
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
					return nil, formatErr("container", "truncated extended box size")
				}
				return nil, eerr
			}
			extSize := binary.BigEndian.Uint64(eb[:])
			if extSize < 16 {
				return nil, formatErr("container", "invalid extended box size")
			}
			payloadLen = extSize - 16
		default:
			if rawSize < 8 {
				return nil, formatErr("container", "invalid box size")
			}
			payloadLen = uint64(rawSize - 8)
		}
		if boxIdx == 1 {
			if boxType != [4]byte{'f', 't', 'y', 'p'} || unbounded || payloadLen < 12 || (payloadLen-8)%4 != 0 {
				return nil, formatErr("container", "second box must be ftyp")
			}
			if memErr := checkLimitsMemory(limits, payloadLen, "streaming ftyp box"); memErr != nil {
				return nil, memErr
			}
			if payloadLen > 1<<20 {
				return nil, formatErr("container", "ftyp box exceeds maximum size")
			}
			ftyp := make([]byte, payloadLen)
			if _, ferr := readExact(ftyp); ferr != nil {
				if ferr == io.EOF || ferr == io.ErrUnexpectedEOF {
					return nil, formatErr("container", "truncated ftyp box")
				}
				return nil, ferr
			}
			if !bytes.Equal(ftyp[:4], []byte("jxl ")) {
				return nil, formatErr("container", "second box must be ftyp")
			}
			minorVer = binary.BigEndian.Uint32(ftyp[4:8])
			hasCompat := false
			for off := 8; off < len(ftyp); off += 4 {
				if bytes.Equal(ftyp[off:off+4], []byte("jxl ")) {
					hasCompat = true
					break
				}
			}
			if !hasCompat {
				return nil, formatErr("container", "ftyp box missing jxl compatible brand")
			}
			boxIdx++
			continue
		}
		if boxType == [4]byte{'J', 'X', 'L', ' '} || boxType == [4]byte{'f', 't', 'y', 'p'} {
			return nil, formatErr("container", "duplicate signature or ftyp box")
		}
		if boxType == [4]byte{'j', 'x', 'l', 'l'} {
			if boxIdx != 2 || unbounded || payloadLen != 1 {
				return nil, formatErr("container", "invalid jxll box")
			}
			var lv [1]byte
			if _, lerr := readExact(lv[:]); lerr != nil {
				if lerr == io.EOF || lerr == io.ErrUnexpectedEOF {
					return nil, formatErr("container", "truncated jxll box")
				}
				return nil, lerr
			}
			if lv[0] != 5 && lv[0] != 10 {
				return nil, unsupportedErr("container", "unsupported jxll level")
			}
			boxIdx++
			continue
		}
		if boxType == [4]byte{'b', 'r', 'o', 'b'} {
			if !unbounded && payloadLen < 4 {
				return nil, formatErr("container", "truncated brob box")
			}
			var innerType [4]byte
			if _, berr := readExact(innerType[:]); berr != nil {
				if berr == io.EOF || berr == io.ErrUnexpectedEOF {
					return nil, formatErr("container", "truncated brob box")
				}
				return nil, berr
			}
			if isForbiddenBrobType(innerType) {
				return nil, formatErr("container", "forbidden payload box type inside brob")
			}
			if unbounded {
				return nil, formatErr("container", "container missing codestream box")
			}
			payloadLen -= 4
		}
		if boxType == [4]byte{'j', 'x', 'l', 'c'} || boxType == [4]byte{'j', 'x', 'l', 'p'} {
			if boxType == [4]byte{'j', 'x', 'l', 'c'} {
				if hasJxlc || hasJxlp {
					return nil, formatErr("container", "duplicate or conflicting jxlc box")
				}
				hasJxlc = true
			} else {
				if hasJxlc || (!unbounded && payloadLen < 4) {
					return nil, formatErr("container", "invalid jxlp box")
				}
				hasJxlp = true
				var idxBytes [4]byte
				if _, ierr := readExact(idxBytes[:]); ierr != nil {
					if ierr == io.EOF || ierr == io.ErrUnexpectedEOF {
						return nil, formatErr("container", "truncated jxlp index")
					}
					return nil, ierr
				}
				idxRaw := binary.BigEndian.Uint32(idxBytes[:])
				isLast := (idxRaw & 0x80000000) != 0
				idx := idxRaw & 0x7fffffff
				if unbounded && !isLast && (minorVer == 0 || !jxlpEnded) {
					return nil, formatErr("container", "unbounded jxlp box must be terminating")
				}
				if minorVer == 0 {
					if jxlpEnded || idx != expectedJxlpIdx {
						return nil, formatErr("container", "out-of-order jxlp index")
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
						return nil, formatErr("container", "duplicate jxlp index")
					}
					if isLast {
						if jxlpEnded {
							return nil, formatErr("container", "duplicate terminating jxlp box")
						}
						jxlpEnded = true
						jxlpLastIdx = idx
					}
					if !unbounded {
						payloadLen -= 4
						if memErr := checkLimitsMemory(limits, uint64(len(csBuf))+jxlpBuffered+payloadLen, "streaming jxlp part"); memErr != nil {
							return nil, memErr
						}
						part := make([]byte, payloadLen)
						if _, perr := readExact(part); perr != nil {
							if perr == io.EOF || perr == io.ErrUnexpectedEOF {
								return nil, formatErr("container", "box extends past end of file")
							}
							return nil, perr
						}
						jxlpParts[idx] = part
						jxlpBuffered += uint64(len(part))
					} else {
						var maxRead uint64
						if limits.MaxInputBytes > 0 {
							if totalRead >= limits.MaxInputBytes {
								return nil, limitErr("input", limits.MaxInputBytes, totalRead+1, "input size exceeds limit")
							}
							maxRead = limits.MaxInputBytes - totalRead
						}
						if limits.MaxMemoryBytes > 0 {
							used := uint64(len(csBuf)) + jxlpBuffered
							if used >= limits.MaxMemoryBytes {
								return nil, limitErr("memory", limits.MaxMemoryBytes, used+1, "streaming jxlp part")
							}
							remMem := limits.MaxMemoryBytes - used
							if maxRead == 0 || remMem < maxRead {
								maxRead = remMem
							}
						}
						part, rerr := readAllWithLimit(r, maxRead)
						if rerr != nil {
							return nil, rerr
						}
						totalRead += uint64(len(part))
						if limErr := checkLimitsInput(limits, totalRead); limErr != nil {
							return nil, limErr
						}
						jxlpParts[idx] = part
						jxlpBuffered += uint64(len(part))
					}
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
						hdr, perr := readCodestreamHeader(br, limits)
						if perr == nil {
							return hdr, nil
						}
						if shouldStopOnParseErr(br, perr) {
							return nil, perr
						}
					}
					if jxlpEnded && expectedJxlpIdx == jxlpLastIdx+1 && len(jxlpParts) == 0 {
						br := newBitReader(csBuf)
						return readCodestreamHeader(br, limits)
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
				want := chunkSize
				if !unbounded && uint64(want) > rem {
					want = int(rem)
				}
				chunk := make([]byte, want)
				nr, rerr := r.Read(chunk)
				if nr > 0 {
					totalRead += uint64(nr)
					if limErr := checkLimitsInput(limits, totalRead); limErr != nil {
						return nil, limErr
					}
					if memErr := checkLimitsMemory(limits, uint64(len(csBuf))+uint64(nr), "streaming header buffer"); memErr != nil {
						return nil, memErr
					}
					if !unbounded {
						rem -= uint64(nr)
					}
					csBuf = append(csBuf, chunk[:nr]...)
					br := newBitReader(csBuf)
					hdr, perr := readCodestreamHeader(br, limits)
					if perr == nil {
						return hdr, nil
					}
					if shouldStopOnParseErr(br, perr) {
						return nil, perr
					}
					if chunkSize < 256*1024 {
						chunkSize *= 2
					}
				}
				if rerr == io.EOF {
					if !unbounded && rem > 0 {
						return nil, formatErr("container", "box extends past end of file")
					}
					break
				}
				if rerr != nil {
					return nil, rerr
				}
			}
			if hasJxlc || jxlpEnded {
				br := newBitReader(csBuf)
				return readCodestreamHeader(br, limits)
			}
			boxIdx++
			continue
		}
		if unbounded {
			return nil, formatErr("container", "container missing codestream box")
		}
		if payloadLen > math.MaxInt64 {
			return nil, formatErr("container", "box extends past end of file")
		}
		if limits.MaxInputBytes > 0 && payloadLen > limits.MaxInputBytes-totalRead {
			return nil, limitErr("input", limits.MaxInputBytes, totalRead+payloadLen, "input size exceeds limit")
		}
		skipped, serr := io.CopyN(io.Discard, r, int64(payloadLen))
		totalRead += uint64(skipped)
		if serr != nil {
			if serr == io.EOF {
				return nil, formatErr("container", "box extends past end of file")
			}
			return nil, serr
		}
		boxIdx++
	}
}

// brotliDecompress 解压brob盒中的Brotli载荷并按Limits.MaxMemoryBytes限制输出大小
// 入参: src Brotli压缩字节切片, limits 资源上限配置
// 返回: []byte 解压后的原始字节切片, error 解压失败或超过内存上限时返回错误
func brotliDecompress(src []byte, limits Limits) ([]byte, error) {
	r := brotli.NewReader(bytes.NewReader(src))
	if limits.MaxMemoryBytes > 0 {
		readCap := int64(math.MaxInt64)
		if limits.MaxMemoryBytes < uint64(math.MaxInt64) {
			readCap = int64(limits.MaxMemoryBytes) + 1
		}
		lr := io.LimitReader(r, readCap)
		out, err := io.ReadAll(lr)
		if err != nil {
			return nil, formatErrf("brotli", "decompress failed: %v", err)
		}
		if uint64(len(out)) > limits.MaxMemoryBytes {
			return nil, limitErr("memory", limits.MaxMemoryBytes, uint64(len(out)), "brotli payload exceeds memory limit")
		}
		return out, nil
	}
	out, err := io.ReadAll(r)
	if err != nil {
		return nil, formatErrf("brotli", "decompress failed: %v", err)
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
// 入参: data jxli盒原始载荷
// 返回: *FrameIndex 帧索引结构, error 载荷截断或参数非法时返回错误
func parseFrameIndex(data []byte) (*FrameIndex, error) {
	nf, n, err := readVarint(data)
	if err != nil {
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
	entries := make([]FrameIndexEntry, 0, min(nf, 1024))
	for range nf {
		off, n1, err := readVarint(data[pos:])
		if err != nil {
			return nil, formatErr("jxli", "truncated entry offset")
		}
		pos += n1
		dur, n2, err := readVarint(data[pos:])
		if err != nil {
			return nil, formatErr("jxli", "truncated entry duration")
		}
		pos += n2
		fc, n3, err := readVarint(data[pos:])
		if err != nil {
			return nil, formatErr("jxli", "truncated entry frame count")
		}
		pos += n3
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
	if fi == nil || fi.TNum == 0 || fi.TDen == 0 {
		return nil, formatErr("jxli", "invalid frame index")
	}
	out := appendVarint(nil, uint64(len(fi.Entries)))
	out = binary.BigEndian.AppendUint32(out, fi.TNum)
	out = binary.BigEndian.AppendUint32(out, fi.TDen)
	for _, e := range fi.Entries {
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
	if altICCSize > 0 {
		br := newBitReader(data[pos : pos+int(altICCSize)])
		icc, err := decodeICCProfile(br, limits)
		if err != nil {
			return nil, err
		}
		if err := br.zeroPadToByte(); err != nil {
			return nil, err
		}
		if uint64(br.byteOffset()) != altICCSize {
			return nil, formatErr("jhgm", "trailing bytes in gain map ICC")
		}
		gm.AltICC = icc
		pos += int(altICCSize)
	}
	cs := data[pos:]
	if len(cs) > 0 && detectFormat(cs) != FormatCodestream {
		return nil, formatErr("jhgm", "gain map payload must be bare JXL codestream")
	}
	gm.Codestream = append([]byte(nil), cs...)
	return gm, nil
}

// encodeGainMap 将GainMap结构编码为ISO/IEC 18181-2 jhgm盒载荷字节
// 入参: gm 增益图结构
// 返回: []byte 序列化后的jhgm载荷, error 增益图为空、版本不支持或字段长度超限时返回错误
func encodeGainMap(gm *GainMap) ([]byte, error) {
	if gm == nil {
		return nil, formatErr("jhgm", "nil gain map")
	}
	if gm.Version != 0 {
		return nil, unsupportedErr("jhgm", "unsupported jhgm version")
	}
	if len(gm.Metadata) > 0xffff {
		return nil, formatErr("jhgm", "gain map metadata exceeds 65535 bytes")
	}
	if len(gm.Codestream) > 0 && detectFormat(gm.Codestream) != FormatCodestream {
		return nil, formatErr("jhgm", "gain map payload must be bare JXL codestream")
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
		if len(x) == 0 {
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
	if usePartial {
		for csPos < len(codestream) || nextJxlpIdx == 0 {
			end := min(csPos+partialSize, len(codestream))
			chunk := codestream[csPos:end]
			csPos = end
			idx := nextJxlpIdx
			if csPos >= len(codestream) {
				idx |= 0x80000000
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
