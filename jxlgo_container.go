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

// parsedContainer 保存解析后的JXL容器或裸码流元数据、原始盒列表与拼接后的主码流
type parsedContainer struct {
	format         Format
	level          uint8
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

// parseContainerOrCodestream 校验输入上限并自动解析JXL裸码流或ISOBMFF容器
// 入参: data 原始输入字节数据, limits 资源上限配置
// 返回: *parsedContainer 解析结果, error 超限或签名与结构非法时返回错误
func parseContainerOrCodestream(data []byte, limits Limits) (*parsedContainer, error) {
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
		return parseContainer(data, limits)
	default:
		return nil, formatErr("container", "unrecognized JXL signature")
	}
}

// parseContainer 解析ISOBMFF JXL容器中的全部顶层盒、brob压缩盒及jxlc/jxlp码流载荷
// 入参: data 容器原始字节数据, limits 资源上限配置
// 返回: *parsedContainer 容器解析结果, error 盒结构非法、重复或内存超限时返回错误
func parseContainer(data []byte, limits Limits) (*parsedContainer, error) {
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
	for pos < len(data) {
		if pos+8 > len(data) {
			return nil, formatErr("container", "truncated box header")
		}
		rawSize := binary.BigEndian.Uint32(data[pos : pos+4])
		var boxType [4]byte
		copy(boxType[:], data[pos+4:pos+8])
		hdrLen := 8
		var payloadEnd int
		switch rawSize {
		case 0:
			payloadEnd = len(data)
		case 1:
			if pos+16 > len(data) {
				return nil, formatErr("container", "truncated extended box size")
			}
			extSize := binary.BigEndian.Uint64(data[pos+8 : pos+16])
			if extSize < 16 {
				return nil, formatErr("container", "invalid extended box size")
			}
			hdrLen = 16
			if extSize > uint64(len(data)-pos) {
				return nil, formatErr("container", "box extends past end of file")
			}
			payloadEnd = pos + int(extSize)
		default:
			if rawSize < 8 {
				return nil, formatErr("container", "invalid box size")
			}
			if uint64(rawSize) > uint64(len(data)-pos) {
				return nil, formatErr("container", "box extends past end of file")
			}
			payloadEnd = pos + int(rawSize)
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
			effType := boxType
			effData := payload
			compressed := false
			if boxType == [4]byte{'b', 'r', 'o', 'b'} {
				if len(payload) < 4 {
					return nil, formatErr("container", "truncated brob box")
				}
				copy(effType[:], payload[:4])
				if effType == [4]byte{'b', 'r', 'o', 'b'} || effType == [4]byte{'j', 'b', 'r', 'd'} || (effType[0] == 'j' && effType[1] == 'x' && effType[2] == 'l') {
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
				if hasJxlc || jxlpEnded || len(effData) < 4 {
					return nil, formatErr("container", "invalid jxlp box")
				}
				hasJxlp = true
				idxRaw := binary.BigEndian.Uint32(effData[:4])
				isLast := (idxRaw & 0x80000000) != 0
				idx := idxRaw & 0x7fffffff
				if idx != expectedJxlpIdx {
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
		if !jxlpEnded {
			return nil, formatErr("container", "missing terminating jxlp box")
		}
		res.codestream = jxlpBuf.Bytes()
	}
	if !hasJxlc && !hasJxlp {
		return nil, formatErr("container", "container missing codestream box")
	}
	return res, nil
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
	if gm.HasAltColor {
		if gm.AltColorEncoding.WantICC != (altICCSize > 0) {
			return nil, formatErr("jhgm", "gain map alternate colour encoding ICC presence mismatch")
		}
	} else if altICCSize > 0 {
		return nil, formatErr("jhgm", "gain map ICC present without alternate colour encoding")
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
	if gm.HasAltColor {
		if gm.AltColorEncoding.WantICC != (len(gm.AltICC) > 0) {
			return nil, formatErr("jhgm", "gain map alternate colour encoding ICC presence mismatch")
		}
	} else if len(gm.AltICC) > 0 {
		return nil, formatErr("jhgm", "gain map ICC present without alternate colour encoding")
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

// appendMaybeCompressedBox 追加原始顶层盒或将其经Brotli压缩后包装为brob盒
// 入参: dst 目标字节切片, boxType 4字节盒类型标识, payload 盒载荷字节, compress 是否启用Brotli压缩
// 返回: []byte 追加后的字节切片, error 压缩失败时返回错误
func appendMaybeCompressedBox(dst []byte, boxType [4]byte, payload []byte, compress bool) ([]byte, error) {
	if !compress {
		return appendBox(dst, boxType, payload), nil
	}
	if boxType == [4]byte{'b', 'r', 'o', 'b'} || boxType == [4]byte{'j', 'b', 'r', 'd'} || (boxType[0] == 'j' && boxType[1] == 'x' && boxType[2] == 'l') {
		return nil, formatErr("container", "forbidden payload box type inside brob")
	}
	comp, err := brotliCompress(payload, brotli.DefaultCompression)
	if err != nil {
		return nil, err
	}
	brobPayload := make([]byte, 4+len(comp))
	copy(brobPayload[:4], boxType[:])
	copy(brobPayload[4:], comp)
	return appendBox(dst, [4]byte{'b', 'r', 'o', 'b'}, brobPayload), nil
}

// buildContainer 按JXL容器规范封装签名盒、ftyp盒、元数据盒、jbrd盒与jxlc/jxlp码流盒
// 入参: codestream 完整JXL码流, level jxll档次（0或5省略）, exif 主Exif数据, exifOffset 首条Exif的TIFF偏移, exifs 多条Exif列表, xmls XMP/XML列表, jumbfs JUMBF列表, fi 可选帧索引, gm 可选增益图, jbrd 可选JPEG重建数据, extraBoxes 自定义扩展盒列表, compressMeta 是否压缩元数据盒, partialSize jxlp分片字节大小（非正数使用jxlc）, headerLen 首个jxlp分片优先对齐的码流头长度
// 返回: []byte 封装完成的JXL容器字节切片, error 子盒序列化或压缩失败时返回错误
func buildContainer(codestream []byte, level uint8, exif []byte, exifOffset uint32, exifs [][]byte, xmls [][]byte, jumbfs [][]byte, fi *FrameIndex, gm *GainMap, jbrd []byte, extraBoxes []Box, compressMeta bool, partialSize int, headerLen int) ([]byte, error) {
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
	allExifs := exifs
	if len(allExifs) == 0 && len(exif) > 0 {
		allExifs = [][]byte{exif}
	}
	for i, ex := range allExifs {
		if len(ex) == 0 {
			continue
		}
		off := uint32(0)
		if i == 0 {
			off = exifOffset
		}
		exifBuf := make([]byte, 4+len(ex))
		binary.BigEndian.PutUint32(exifBuf[:4], off)
		copy(exifBuf[4:], ex)
		var err error
		out, err = appendMaybeCompressedBox(out, [4]byte{'E', 'x', 'i', 'f'}, exifBuf, compressMeta)
		if err != nil {
			return nil, err
		}
	}
	for _, x := range xmls {
		if len(x) == 0 {
			continue
		}
		var err error
		out, err = appendMaybeCompressedBox(out, [4]byte{'x', 'm', 'l', ' '}, x, compressMeta)
		if err != nil {
			return nil, err
		}
	}
	for _, j := range jumbfs {
		if len(j) == 0 {
			continue
		}
		var err error
		out, err = appendMaybeCompressedBox(out, [4]byte{'j', 'u', 'm', 'b'}, j, compressMeta)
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
		var err error
		out, err = appendMaybeCompressedBox(out, b.Type, b.Data, b.Compressed)
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}
