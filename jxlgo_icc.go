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
	"math"
	"slices"
)

// maxICCSize 指定规范Level10允许的最大ICC配置文件字节上限（256MiB）
const maxICCSize = uint64(1 << 28)

// iccTagStrings与iccTypeStrings保存JXL ICC预测压缩使用的标准标签字典与数据类型签名表
var (
	iccTagStrings = [17]string{
		"cprt", "wtpt", "bkpt", "rXYZ", "gXYZ", "bXYZ", "kXYZ", "rTRC", "gTRC",
		"bTRC", "kTRC", "chad", "desc", "chrm", "dmnd", "dmdd", "lumi",
	}
	iccTypeStrings = [8]string{
		"XYZ ", "desc", "text", "mluc", "para", "curv", "sf32", "gbd ",
	}
)

// iccContext 根据字节位置与前两个已解码字节计算ICC熵编码上下文索引（0至40）
// 入参: i 当前字节索引, b1 前1字节值, b2 前2字节值
// 返回: int 上下文索引
func iccContext(i int, b1, b2 byte) int {
	if i <= 128 {
		return 0
	}
	var p1, p2 int
	switch {
	case b1 >= 'a' && b1 <= 'z':
		p1 = 0
	case b1 >= 'A' && b1 <= 'Z':
		p1 = 0
	case b1 >= '0' && b1 <= '9':
		p1 = 1
	case b1 == '.' || b1 == ',':
		p1 = 1
	case b1 <= 1:
		p1 = 2 + int(b1)
	case b1 > 1 && b1 < 16:
		p1 = 4
	case b1 > 240 && b1 < 255:
		p1 = 5
	case b1 == 255:
		p1 = 6
	default:
		p1 = 7
	}
	switch {
	case b2 >= 'a' && b2 <= 'z':
		p2 = 0
	case b2 >= 'A' && b2 <= 'Z':
		p2 = 0
	case b2 >= '0' && b2 <= '9':
		p2 = 1
	case b2 == '.' || b2 == ',':
		p2 = 1
	case b2 < 16:
		p2 = 2
	case b2 > 240:
		p2 = 3
	default:
		p2 = 4
	}
	return 1 + p1 + p2*8
}

// iccHeaderPrediction 预测128字节ICC头中指定偏移处的默认字节值
// 入参: i 头部字节偏移, outputSize ICC总字节长度, header 已重建的头部前缀
// 返回: byte 预测字节值
func iccHeaderPrediction(i int, outputSize uint32, header []byte) byte {
	switch {
	case i >= 0 && i <= 3:
		return byte(outputSize >> (8 * (3 - i)))
	case i == 8:
		return 4
	case i >= 12 && i <= 23:
		return "mntrRGB XYZ "[i-12]
	case i >= 36 && i <= 39:
		return "acsp"[i-36]
	case (i == 41 || i == 42) && header[40] == 'A':
		return 'P'
	case i == 43 && header[40] == 'A':
		return 'L'
	case i == 41 && header[40] == 'M':
		return 'S'
	case i == 42 && header[40] == 'M':
		return 'F'
	case i == 43 && header[40] == 'M':
		return 'T'
	case i == 42 && header[40] == 'S' && header[41] == 'G':
		return 'I'
	case i == 43 && header[40] == 'S' && header[41] == 'G':
		return ' '
	case i == 42 && header[40] == 'S' && header[41] == 'U':
		return 'N'
	case i == 43 && header[40] == 'S' && header[41] == 'U':
		return 'W'
	case i == 70:
		return 246
	case i == 71:
		return 214
	case i == 73:
		return 1
	case i == 78:
		return 211
	case i == 79:
		return 45
	case i >= 80 && i < 84:
		return header[4+i-80]
	default:
		return 0
	}
}

// iccUnshuffleTo 按给定字节宽度将源切片反重排直接写入等长目标切片
// 入参: dst 目标字节切片, src 待反重排源字节切片, width 重排元素字节宽度
func iccUnshuffleTo(dst, src []byte, width int) {
	n := len(src)
	if width <= 1 || n <= 1 {
		copy(dst, src)
		return
	}
	height := (n + width - 1) / width
	j, s := 0, 0
	for i := range n {
		dst[i] = src[j]
		j += height
		if j >= n {
			s++
			j = s
		}
	}
}

// iccShuffle 按指定通道宽度对ICC数据块执行正向字节交织重排
// 入参: src 原始字节切片, width 单元素字节宽度（2或4）
// 返回: []byte 重排后的字节切片
func iccShuffle(src []byte, width int) []byte {
	n := len(src)
	if width <= 1 || n <= 1 {
		return append([]byte(nil), src...)
	}
	out := make([]byte, n)
	height := (n + width - 1) / width
	j, s := 0, 0
	for i := range n {
		out[j] = src[i]
		j += height
		if j >= n {
			s++
			j = s
		}
	}
	return out
}

// decodeICCProfile 从码流熵解码ICC压缩字节流并还原完整ICC配置文件
// 入参: br 比特流读取器, limits 资源上限配置
// 返回: []byte 解码后的ICC配置文件字节, error 熵解码失败、格式非法或内存超限时返回错误
func decodeICCProfile(br *bitReader, limits Limits) ([]byte, error) {
	return decodeICCProfileCtx(context.Background(), br, limits)
}

// decodeICCProfileCtx 在上下文取消与累计内存预算约束下从码流熵解码并还原完整ICC配置文件
// 入参: ctx 用于取消控制的上下文, br 比特流读取器, limits 资源上限配置
// 返回: []byte 解码后的ICC配置文件字节, error 取消、熵解码失败、格式非法或内存超限时返回错误
func decodeICCProfileCtx(ctx context.Context, br *bitReader, limits Limits) ([]byte, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	encSize, err := br.readU64()
	if err != nil {
		return nil, err
	}
	if encSize == 0 || encSize > maxICCSize+65536 {
		return nil, formatErr("icc", "encoded ICC size overflow")
	}
	if err := checkLimitsMemory(limits, encSize, "encoded ICC stream"); err != nil {
		return nil, err
	}
	ed, err := newEntropyDecoderCtx(ctx, br, 41, limits, encSize)
	if err != nil {
		return nil, err
	}
	edReleased := false
	defer func() {
		if !edReleased {
			ed.release()
		}
	}()
	edMem := ed.memoryBytes()
	enc := make([]byte, 0, min(encSize, 65536))
	var b1, b2 byte
	checkedPreamble := false
	var outSize uint64
	var cmdSize uint64
	var preambleEnd int
	for i := uint64(0); i < encSize; i++ {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		c := iccContext(int(i), b1, b2)
		v, err := ed.readUint(br, c)
		if err != nil {
			return nil, err
		}
		if v > 255 {
			return nil, formatErr("icc", "encoded ICC byte exceeds 255")
		}
		b := byte(v)
		enc = append(enc, b)
		b2 = b1
		b1 = b
		if !checkedPreamble && (len(enc) == 20 || i+1 == encSize) {
			checkedPreamble = true
			outSz, n1, perr := readVarint(enc)
			if perr != nil || outSz == 0 || outSz > maxICCSize || outSz+65536 < encSize {
				return nil, formatErr("icc", "invalid ICC preamble size")
			}
			cmdSz, n2, perr2 := readVarint(enc[n1:])
			if perr2 != nil || cmdSz > encSize-uint64(n1+n2) {
				return nil, formatErr("icc", "invalid ICC command stream size")
			}
			peakMem := encSize + outSz
			if edMem <= math.MaxUint64-peakMem {
				peakMem += edMem
			} else {
				peakMem = math.MaxUint64
			}
			if err := checkLimitsMemory(limits, peakMem, "ICC decode buffers"); err != nil {
				return nil, err
			}
			outSize = outSz
			cmdSize = cmdSz
			preambleEnd = n1 + n2
		}
	}
	if err := ed.finish(br); err != nil {
		return nil, err
	}
	ed.release()
	edReleased = true
	cmds := enc[preambleEnd : preambleEnd+int(cmdSize)]
	data := enc[preambleEnd+int(cmdSize):]
	return unpackICCStreamCtx(ctx, outSize, cmds, data, limits, encSize)
}

// unpackICCStream 解析已校验的ICC命令流与数据流并重建原始ICC配置文件
// 入参: outSize64 目标ICC配置文件字节总数, cmds ICC命令流切片, data ICC数据流切片
// 返回: []byte 重建后的ICC配置文件字节, error 命令非法或数据截断时返回错误
func unpackICCStream(outSize64 uint64, cmds, data []byte) ([]byte, error) {
	return unpackICCStreamCtx(context.Background(), outSize64, cmds, data, Limits{MaxMemoryBytes: LimitsUnlimited}, 0)
}

// unpackICCStreamCtx 在上下文取消与累计内存预算约束下解析ICC命令流与数据流并重建原始ICC配置文件
// 入参: ctx 用于取消控制的上下文, outSize64 目标ICC配置文件字节总数, cmds ICC命令流切片, data ICC数据流切片, limits 资源上限配置, baseMem 调用方仍同时驻留的编码缓冲字节数
// 返回: []byte 重建后的ICC配置文件字节, error 取消、超限、命令非法或数据截断时返回错误
func unpackICCStreamCtx(ctx context.Context, outSize64 uint64, cmds, data []byte, limits Limits, baseMem uint64) ([]byte, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if outSize64 > math.MaxUint64-baseMem {
		return nil, limitErr("memory", normalizeLimits(limits).MaxMemoryBytes, math.MaxUint64, "ICC unpack buffers")
	}
	if err := checkLimitsMemory(limits, baseMem+outSize64, "ICC unpack buffers"); err != nil {
		return nil, err
	}
	cmdPos := 0
	dataPos := 0
	outSize := int(outSize64)
	out := make([]byte, 0, min(outSize, 65536))
	headerSize := min(128, outSize)
	if dataPos+headerSize > len(data) {
		return nil, formatErr("icc", "truncated ICC header data")
	}
	for i := range headerSize {
		p := iccHeaderPrediction(i, uint32(outSize64), out)
		out = append(out, p+data[dataPos])
		dataPos++
	}
	if outSize <= 128 {
		if cmdPos != len(cmds) || dataPos != len(data) {
			return nil, formatErr("icc", "trailing ICC stream bytes")
		}
		return out, nil
	}
	if len(cmds) == 0 {
		return nil, formatErr("icc", "empty ICC command stream")
	}
	v, n, err := readVarint(cmds[cmdPos:])
	if err != nil {
		return nil, formatErr("icc", "invalid ICC tag count")
	}
	cmdPos += n
	if v != 0 {
		numTags := v - 1
		if outSize < 132 || numTags > 0xffffffff {
			return nil, formatErr("icc", "ICC tag count exceeds output_size")
		}
		out = binary.BigEndian.AppendUint32(out, uint32(numTags))
		prevTagStart := numTags*12 + 128
		prevTagSize := uint64(0)
		for steps := 0; ; steps++ {
			if steps&4095 == 0 {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
			}
			if cmdPos >= len(cmds) {
				return nil, formatErr("icc", "unterminated ICC tag list")
			}
			cmd := cmds[cmdPos]
			cmdPos++
			if cmd == 0 {
				break
			}
			tagcode := cmd & 63
			var tag [4]byte
			switch {
			case tagcode == 1:
				if dataPos+4 > len(data) {
					return nil, formatErr("icc", "truncated custom ICC tag")
				}
				copy(tag[:], data[dataPos:dataPos+4])
				dataPos += 4
			case tagcode == 2:
				tag = [4]byte{'r', 'T', 'R', 'C'}
			case tagcode == 3:
				tag = [4]byte{'r', 'X', 'Y', 'Z'}
			case tagcode >= 4 && tagcode < 21:
				copy(tag[:], iccTagStrings[tagcode-4])
			default:
				return nil, formatErr("icc", "invalid ICC tagcode")
			}
			tagStart := prevTagStart + prevTagSize
			if cmd&64 != 0 {
				ts, n, err := readVarint(cmds[cmdPos:])
				if err != nil {
					return nil, formatErr("icc", "invalid ICC tagstart")
				}
				cmdPos += n
				tagStart = ts
			}
			tagSize := prevTagSize
			tagStr := string(tag[:])
			if tagStr == "rXYZ" || tagStr == "gXYZ" || tagStr == "bXYZ" || tagStr == "kXYZ" || tagStr == "wtpt" || tagStr == "bkpt" || tagStr == "lumi" {
				tagSize = 20
			}
			if cmd&128 != 0 {
				ts, n, err := readVarint(cmds[cmdPos:])
				if err != nil {
					return nil, formatErr("icc", "invalid ICC tagsize")
				}
				cmdPos += n
				tagSize = ts
			}
			if tagStart > 0xffffffff || tagSize > 0xffffffff {
				return nil, formatErr("icc", "ICC tag offset or size overflows uint32")
			}
			prevTagStart = tagStart
			prevTagSize = tagSize
			out = append(out, tag[:]...)
			out = binary.BigEndian.AppendUint32(out, uint32(tagStart))
			out = binary.BigEndian.AppendUint32(out, uint32(tagSize))
			if tagcode == 2 {
				out = append(out, 'g', 'T', 'R', 'C')
				out = binary.BigEndian.AppendUint32(out, uint32(tagStart))
				out = binary.BigEndian.AppendUint32(out, uint32(tagSize))
				out = append(out, 'b', 'T', 'R', 'C')
				out = binary.BigEndian.AppendUint32(out, uint32(tagStart))
				out = binary.BigEndian.AppendUint32(out, uint32(tagSize))
			} else if tagcode == 3 {
				if tagSize > (0xffffffff-tagStart)/2 {
					return nil, formatErr("icc", "ICC XYZ tag offsets overflow uint32")
				}
				out = append(out, 'g', 'X', 'Y', 'Z')
				out = binary.BigEndian.AppendUint32(out, uint32(tagStart+tagSize))
				out = binary.BigEndian.AppendUint32(out, uint32(tagSize))
				out = append(out, 'b', 'X', 'Y', 'Z')
				out = binary.BigEndian.AppendUint32(out, uint32(tagStart+2*tagSize))
				out = binary.BigEndian.AppendUint32(out, uint32(tagSize))
			}
			if len(out) > outSize {
				return nil, formatErr("icc", "ICC tag list exceeds output_size")
			}
		}
	}
	for cmdSteps := 0; cmdPos < len(cmds); cmdSteps++ {
		if cmdSteps&63 == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		cmd := cmds[cmdPos]
		cmdPos++
		switch {
		case cmd == 1:
			num, n, err := readVarint(cmds[cmdPos:])
			if err != nil {
				return nil, formatErr("icc", "invalid ICC cmd 1")
			}
			cmdPos += n
			if num > uint64(len(data)-dataPos) || num > uint64(outSize-len(out)) {
				return nil, formatErr("icc", "truncated ICC cmd 1 data")
			}
			out = append(out, data[dataPos:dataPos+int(num)]...)
			dataPos += int(num)
		case cmd == 2 || cmd == 3:
			num, n, err := readVarint(cmds[cmdPos:])
			if err != nil {
				return nil, formatErr("icc", "invalid ICC shuffle cmd")
			}
			cmdPos += n
			if num > uint64(len(data)-dataPos) || num > uint64(outSize-len(out)) {
				return nil, formatErr("icc", "truncated ICC shuffle data")
			}
			w := 2
			if cmd == 3 {
				w = 4
			}
			oldLen := len(out)
			out = slices.Grow(out, int(num))[:oldLen+int(num)]
			iccUnshuffleTo(out[oldLen:], data[dataPos:dataPos+int(num)], w)
			dataPos += int(num)
		case cmd == 4:
			if cmdPos >= len(cmds) {
				return nil, formatErr("icc", "truncated ICC predict flags")
			}
			flags := cmds[cmdPos]
			cmdPos++
			width := int(flags&3) + 1
			order := int(flags&12) >> 2
			if flags >= 32 || width == 3 || order == 3 {
				return nil, formatErr("icc", "invalid ICC predict width or order")
			}
			strideU := uint64(width)
			if flags&16 != 0 {
				st, n, err := readVarint(cmds[cmdPos:])
				if err != nil {
					return nil, formatErr("icc", "invalid ICC predict stride")
				}
				cmdPos += n
				strideU = st
			}
			if len(out) == 0 || strideU < uint64(width) || strideU > uint64(len(out)-1)/4 {
				return nil, formatErr("icc", "invalid ICC predict stride bounds")
			}
			stride := int(strideU)
			num, n, err := readVarint(cmds[cmdPos:])
			if err != nil {
				return nil, formatErr("icc", "invalid ICC predict num")
			}
			cmdPos += n
			if num > uint64(len(data)-dataPos) || num > uint64(outSize-len(out)) {
				return nil, formatErr("icc", "truncated ICC predict data")
			}
			buf := data[dataPos : dataPos+int(num)]
			dataPos += int(num)
			if width == 2 || width == 4 {
				if num > math.MaxUint64-(baseMem+outSize64) {
					return nil, limitErr("memory", normalizeLimits(limits).MaxMemoryBytes, math.MaxUint64, "ICC predict unshuffle buffer")
				}
				if err := checkLimitsMemory(limits, baseMem+outSize64+num, "ICC predict unshuffle buffer"); err != nil {
					return nil, err
				}
				unshuf := make([]byte, int(num))
				iccUnshuffleTo(unshuf, buf, width)
				buf = unshuf
			}
			for i := 0; i < int(num); i += width {
				if i&4095 == 0 {
					if err := ctx.Err(); err != nil {
						return nil, err
					}
				}
				var prev [3]uint32
				for j := range order + 1 {
					off := len(out) - stride*(j+1)
					if off < 0 || off+width > len(out) {
						return nil, formatErr("icc", "ICC predict reference out of bounds")
					}
					var pv uint32
					switch width {
					case 1:
						pv = uint32(out[off])
					case 2:
						pv = uint32(binary.BigEndian.Uint16(out[off : off+2]))
					case 4:
						pv = binary.BigEndian.Uint32(out[off : off+4])
					}
					prev[j] = pv
				}
				var p uint32
				switch order {
				case 0:
					p = prev[0]
				case 1:
					p = 2*prev[0] - prev[1]
				case 2:
					p = 3*prev[0] - 3*prev[1] + prev[2]
				}
				for j := 0; j < width && i+j < int(num); j++ {
					val := buf[i+j] + byte(p>>(8*(width-1-j)))
					out = append(out, val)
				}
			}
		case cmd == 10:
			if dataPos+12 > len(data) {
				return nil, formatErr("icc", "truncated ICC XYZ data")
			}
			out = append(out, 'X', 'Y', 'Z', ' ', 0, 0, 0, 0)
			out = append(out, data[dataPos:dataPos+12]...)
			dataPos += 12
		case cmd >= 16 && cmd < 24:
			out = append(out, iccTypeStrings[cmd-16]...)
			out = append(out, 0, 0, 0, 0)
		default:
			return nil, formatErrf("icc", "invalid ICC command %d", cmd)
		}
		if len(out) > outSize {
			return nil, formatErr("icc", "ICC decoded size exceeds output_size")
		}
	}
	if len(out) != outSize || dataPos != len(data) {
		return nil, formatErr("icc", "ICC stream size mismatch")
	}
	return out, nil
}

// findICCTagCode 查找标准ICC标签名对应的预设标签码，未命中时返回自定义标签码1
// 入参: tag 4字节ICC标签字符串
// 返回: byte 对应的标签命令码
func findICCTagCode(tag string) byte {
	for i, s := range iccTagStrings {
		if s == tag {
			return byte(4 + i)
		}
	}
	return 1
}

// findICCTypeCmd 检测字节前缀是否匹配预定义ICC类型签名加4个零字节并返回命令码
// 入参: b 待匹配的字节切片
// 返回: byte 对应的类型命令码, bool 是否命中预设类型签名
func findICCTypeCmd(b []byte) (byte, bool) {
	if len(b) < 8 || b[4] != 0 || b[5] != 0 || b[6] != 0 || b[7] != 0 {
		return 0, false
	}
	sig := string(b[:4])
	for i, s := range iccTypeStrings {
		if s == sig {
			return byte(16 + i), true
		}
	}
	return 0, false
}

// encodeICCProfile 将原始ICC配置文件按JXL命令预测与LZ77/ANS熵编码写入比特流
// 入参: bw 比特流写入器, icc 原始ICC配置文件字节
// 返回: error 熵编码失败时返回错误
func encodeICCProfile(bw *bitWriter, icc []byte) error {
	if len(icc) == 0 || uint64(len(icc)) > maxICCSize {
		return formatErr("icc", "invalid ICC profile size")
	}
	outSize := uint64(len(icc))
	var cmds []byte
	var data []byte
	headerSize := min(128, len(icc))
	for i := range headerSize {
		p := iccHeaderPrediction(i, uint32(outSize), icc[:i])
		data = append(data, icc[i]-p)
	}
	if len(icc) > 128 {
		bodyPos := 128
		usedTagTable := false
		if len(icc) >= 132 {
			numTags := uint64(binary.BigEndian.Uint32(icc[128:132]))
			if numTags <= 10000 && 132+numTags*12 <= uint64(len(icc)) {
				usedTagTable = true
				cmds = appendVarint(cmds, numTags+1)
				prevStart := numTags*12 + 128
				prevSize := uint64(0)
				for ti := uint64(0); ti < numTags; {
					off := 132 + int(ti)*12
					tagStr := string(icc[off : off+4])
					tStart := uint64(binary.BigEndian.Uint32(icc[off+4 : off+8]))
					tSize := uint64(binary.BigEndian.Uint32(icc[off+8 : off+12]))
					var tagcode byte
					step := uint64(1)
					if tagStr == "rTRC" && ti+2 < numTags &&
						string(icc[off+12:off+16]) == "gTRC" &&
						string(icc[off+24:off+28]) == "bTRC" &&
						uint64(binary.BigEndian.Uint32(icc[off+16:off+20])) == tStart &&
						uint64(binary.BigEndian.Uint32(icc[off+20:off+24])) == tSize &&
						uint64(binary.BigEndian.Uint32(icc[off+28:off+32])) == tStart &&
						uint64(binary.BigEndian.Uint32(icc[off+32:off+36])) == tSize {
						tagcode = 2
						step = 3
					} else if tagStr == "rXYZ" && ti+2 < numTags &&
						string(icc[off+12:off+16]) == "gXYZ" &&
						string(icc[off+24:off+28]) == "bXYZ" &&
						uint64(binary.BigEndian.Uint32(icc[off+16:off+20])) == tStart+tSize &&
						uint64(binary.BigEndian.Uint32(icc[off+20:off+24])) == tSize &&
						uint64(binary.BigEndian.Uint32(icc[off+28:off+32])) == tStart+2*tSize &&
						uint64(binary.BigEndian.Uint32(icc[off+32:off+36])) == tSize {
						tagcode = 3
						step = 3
					} else {
						tagcode = findICCTagCode(tagStr)
					}
					defStart := prevStart + prevSize
					defSize := prevSize
					if tagStr == "rXYZ" || tagStr == "gXYZ" || tagStr == "bXYZ" || tagStr == "kXYZ" || tagStr == "wtpt" || tagStr == "bkpt" || tagStr == "lumi" {
						defSize = 20
					}
					cmd := tagcode
					if tStart != defStart {
						cmd |= 64
					}
					if tSize != defSize {
						cmd |= 128
					}
					cmds = append(cmds, cmd)
					if tagcode == 1 {
						data = append(data, icc[off:off+4]...)
					}
					if cmd&64 != 0 {
						cmds = appendVarint(cmds, tStart)
					}
					if cmd&128 != 0 {
						cmds = appendVarint(cmds, tSize)
					}
					prevStart = tStart
					prevSize = tSize
					ti += step
				}
				cmds = append(cmds, 0)
				bodyPos = 132 + int(numTags)*12
			}
		}
		if !usedTagTable {
			cmds = appendVarint(cmds, 0)
		}
		rawStart := bodyPos
		flushRaw := func(end int) {
			n := end - rawStart
			if n <= 0 {
				return
			}
			seg := icc[rawStart:end]
			if n >= 32 && n%2 == 0 {
				scoreBytes := func(b []byte) uint64 {
					var s uint64
					for _, x := range b {
						d := int(x)
						if d > 128 {
							d = 256 - d
						}
						s += uint64(d)
					}
					return s
				}
				bestScore := scoreBytes(seg)
				bestMode := byte(1)
				var bestBuf []byte
				p2 := make([]byte, n)
				for i := 0; i < n; i += 2 {
					prevOff := rawStart + i - 2
					pVal := uint32(binary.BigEndian.Uint16(icc[prevOff : prevOff+2]))
					p2[i] = seg[i] - byte(pVal>>8)
					p2[i+1] = seg[i+1] - byte(pVal)
				}
				if sc := scoreBytes(p2); sc*100 < bestScore*90 {
					bestScore = sc
					bestMode = 4
					bestBuf = p2
				}
				p2o1 := make([]byte, n)
				for i := 0; i < n; i += 2 {
					prev0 := uint32(binary.BigEndian.Uint16(icc[rawStart+i-2 : rawStart+i]))
					prev1 := uint32(binary.BigEndian.Uint16(icc[rawStart+i-4 : rawStart+i-2]))
					pVal := 2*prev0 - prev1
					p2o1[i] = seg[i] - byte(pVal>>8)
					p2o1[i+1] = seg[i+1] - byte(pVal)
				}
				if sc := scoreBytes(p2o1); sc*100 < bestScore*95 {
					bestScore = sc
					bestMode = 6
					bestBuf = p2o1
				}
				if n%4 == 0 {
					p4 := make([]byte, n)
					for i := 0; i < n; i += 4 {
						prevOff := rawStart + i - 4
						pVal := binary.BigEndian.Uint32(icc[prevOff : prevOff+4])
						p4[i] = seg[i] - byte(pVal>>24)
						p4[i+1] = seg[i+1] - byte(pVal>>16)
						p4[i+2] = seg[i+2] - byte(pVal>>8)
						p4[i+3] = seg[i+3] - byte(pVal)
					}
					if sc := scoreBytes(p4); sc*100 < bestScore*90 {
						bestMode = 5
						bestBuf = p4
					}
				}
				switch bestMode {
				case 4:
					cmds = append(cmds, 4, 1)
					cmds = appendVarint(cmds, uint64(n))
					data = append(data, iccShuffle(bestBuf, 2)...)
					rawStart = end
					return
				case 6:
					cmds = append(cmds, 4, 5)
					cmds = appendVarint(cmds, uint64(n))
					data = append(data, iccShuffle(bestBuf, 2)...)
					rawStart = end
					return
				case 5:
					cmds = append(cmds, 4, 3)
					cmds = appendVarint(cmds, uint64(n))
					data = append(data, iccShuffle(bestBuf, 4)...)
					rawStart = end
					return
				}
			}
			cmds = append(cmds, 1)
			cmds = appendVarint(cmds, uint64(n))
			data = append(data, seg...)
			rawStart = end
		}
		for pos := bodyPos; pos < len(icc); {
			if pos+20 <= len(icc) && string(icc[pos:pos+4]) == "XYZ " && icc[pos+4] == 0 && icc[pos+5] == 0 && icc[pos+6] == 0 && icc[pos+7] == 0 {
				flushRaw(pos)
				cmds = append(cmds, 10)
				data = append(data, icc[pos+8:pos+20]...)
				pos += 20
				rawStart = pos
				continue
			}
			if tc, ok := findICCTypeCmd(icc[pos:]); ok {
				flushRaw(pos)
				cmds = append(cmds, tc)
				pos += 8
				rawStart = pos
				continue
			}
			pos++
		}
		flushRaw(len(icc))
	}
	enc := appendVarint(nil, outSize)
	enc = appendVarint(enc, uint64(len(cmds)))
	enc = append(enc, cmds...)
	enc = append(enc, data...)
	bw.writeU64(uint64(len(enc)))
	tokens := make([]entropyToken, len(enc))
	var b1, b2 byte
	for i, b := range enc {
		tokens[i] = entropyToken{ctx: uint16(iccContext(i, b1, b2)), val: uint32(b)}
		b2 = b1
		b1 = b
	}
	clusters := make([]uint8, 41)
	for i := 1; i < 41; i++ {
		clusters[i] = uint8(1 + (i-1)%4)
	}
	configs := make([]hybridUintConfig, 5)
	for i := range configs {
		configs[i] = hybridUintConfig{splitExponent: 8, split: 256}
	}
	return encodeEntropyStreamLZ77(bw, 41, tokens, clusters, configs, 0, true)
}
