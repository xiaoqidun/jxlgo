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
	"encoding/binary"
	"math"
)

// bitReader 实现小端位序的JXL比特流读取器并追踪越界读取位数
type bitReader struct {
	data    []byte
	bytePos int
	buf     uint64
	bits    int
	overrun int
}

// bitWriter 实现小端位序的JXL比特流写入器
type bitWriter struct {
	data []byte
	buf  uint64
	bits int
}

// newBitReader 基于输入字节切片创建比特流读取器并预填充缓存
// 入参: data 源字节切片
// 返回: *bitReader 比特流读取器
func newBitReader(data []byte) *bitReader {
	br := &bitReader{data: data}
	br.refill()
	return br
}

// refill 从输入字节切片向位缓存补充字节直至大于56位或耗尽输入
func (br *bitReader) refill() {
	if br.bits <= 56 && len(br.data)-br.bytePos >= 8 {
		v := binary.LittleEndian.Uint64(br.data[br.bytePos:])
		if br.bits == 0 {
			br.buf = v
			br.bytePos += 8
			br.bits = 64
			return
		}
		adv := (64 - br.bits) >> 3
		br.buf |= (v & ((uint64(1) << (adv << 3)) - 1)) << br.bits
		br.bytePos += adv
		br.bits += adv << 3
		return
	}
	for br.bits <= 56 && br.bytePos < len(br.data) {
		br.buf |= uint64(br.data[br.bytePos]) << br.bits
		br.bytePos++
		br.bits += 8
	}
}

// bitPos 返回当前已消费的总比特偏移（含越界读取位数）
// 返回: int 当前比特偏移量
func (br *bitReader) bitPos() int {
	return br.bytePos*8 - br.bits + br.overrun
}

// remainingBits 返回当前尚未消费的剩余比特数
// 返回: int 剩余比特数
func (br *bitReader) remainingBits() int {
	return len(br.data)*8 - br.bitPos()
}

// peekBits 预读低位起指定数量的比特而不推进读取位置
// 入参: n 预读比特数
// 返回: uint64 预读得到的无符号整数值
func (br *bitReader) peekBits(n int) uint64 {
	if n <= 0 {
		return 0
	}
	if n > 64 {
		n = 64
	}
	if br.bits < n {
		br.refill()
	}
	v := br.buf
	if br.bits < n && br.bytePos < len(br.data) {
		b := br.bits
		pos := br.bytePos
		for b < n && pos < len(br.data) {
			v |= uint64(br.data[pos]) << b
			pos++
			b += 8
		}
	}
	if n == 64 {
		return v
	}
	return v & ((uint64(1) << n) - 1)
}

// consumeBits 推进读取位置跳过指定比特数并在越界时累加overrun计数
// 入参: n 要消费的比特数
func (br *bitReader) consumeBits(n int) {
	if n <= 0 {
		return
	}
	if n > 56 {
		br.consumeBits(32)
		br.consumeBits(n - 32)
		return
	}
	if br.bits < n {
		br.refill()
	}
	if br.bits >= n {
		br.buf >>= n
		br.bits -= n
		return
	}
	br.overrun += n - br.bits
	br.buf = 0
	br.bits = 0
}

// readBits 按小端位序读取不超过64位的无符号整数并推进位置
// 入参: n 读取比特数（0至64）
// 返回: uint64 读取结果, error 宽度越界或输入不足时返回错误
func (br *bitReader) readBits(n int) (uint64, error) {
	if n == 0 {
		return 0, nil
	}
	if n < 0 || n > 64 {
		return 0, formatErr("bitstream", "readBits width out of range")
	}
	if n <= 56 {
		if br.bits < n {
			br.refill()
		}
		if br.bits < n {
			br.overrun += n - br.bits
			br.buf = 0
			br.bits = 0
			return 0, formatErr("bitstream", "unexpected end of bitstream")
		}
		v := br.buf & ((uint64(1) << n) - 1)
		br.buf >>= n
		br.bits -= n
		return v, nil
	}
	remBits := uint64(br.bits) + uint64(len(br.data)-br.bytePos)*8
	if remBits < uint64(n) {
		br.overrun += n - int(remBits)
		br.bytePos = len(br.data)
		br.buf = 0
		br.bits = 0
		return 0, formatErr("bitstream", "unexpected end of bitstream")
	}
	lo, err := br.readBits(32)
	if err != nil {
		return 0, err
	}
	hi, err := br.readBits(n - 32)
	if err != nil {
		return 0, err
	}
	return lo | (hi << 32), nil
}

// readBool 读取1比特并解析为布尔值
// 返回: bool 解析结果, error 输入不足时返回错误
func (br *bitReader) readBool() (bool, error) {
	v, err := br.readBits(1)
	if err != nil {
		return false, err
	}
	return v != 0, nil
}

// readU32 按JXL规范的U32四路分布编码读取无符号32位整数
// 入参: c0 第0路偏移常量, b0 第0路附加位宽, c1 第1路偏移常量, b1 第1路附加位宽, c2 第2路偏移常量, b2 第2路附加位宽, c3 第3路偏移常量, b3 第3路附加位宽
// 返回: uint32 解码结果, error 输入不足时返回错误
func (br *bitReader) readU32(c0, b0, c1, b1, c2, b2, c3, b3 uint32) (uint32, error) {
	sel, err := br.readBits(2)
	if err != nil {
		return 0, err
	}
	var c, b uint32
	switch sel {
	case 0:
		c, b = c0, b0
	case 1:
		c, b = c1, b1
	case 2:
		c, b = c2, b2
	default:
		c, b = c3, b3
	}
	if b == 0 {
		return c, nil
	}
	v, err := br.readBits(int(b))
	if err != nil {
		return 0, err
	}
	if uint64(c)+v > math.MaxUint32 {
		return 0, formatErr("bitstream", "U32 value overflows uint32")
	}
	return c + uint32(v), nil
}

// readU64 按JXL规范的U64变长编码读取无符号64位整数
// 返回: uint64 解码结果, error 输入不足时返回错误
func (br *bitReader) readU64() (uint64, error) {
	sel, err := br.readBits(2)
	if err != nil {
		return 0, err
	}
	switch sel {
	case 0:
		return 0, nil
	case 1:
		v, err := br.readBits(4)
		if err != nil {
			return 0, err
		}
		return 1 + v, nil
	case 2:
		v, err := br.readBits(8)
		if err != nil {
			return 0, err
		}
		return 17 + v, nil
	default:
		val, err := br.readBits(12)
		if err != nil {
			return 0, err
		}
		for shift := uint(12); ; shift += 8 {
			more, err := br.readBits(1)
			if err != nil {
				return 0, err
			}
			if more == 0 {
				return val, nil
			}
			if shift == 60 {
				v, err := br.readBits(4)
				if err != nil {
					return 0, err
				}
				return val | (v << 60), nil
			}
			v, err := br.readBits(8)
			if err != nil {
				return 0, err
			}
			val |= v << shift
		}
	}
}

// readEnum 按JXL规范的Enum编码读取不超过63的枚举值
// 返回: uint32 枚举值, error 超出范围或输入不足时返回错误
func (br *bitReader) readEnum() (uint32, error) {
	v, err := br.readU32(0, 0, 1, 0, 2, 4, 18, 6)
	if err != nil {
		return 0, err
	}
	if v > 63 {
		return 0, formatErrf("bitstream", "enum value %d exceeds 63", v)
	}
	return v, nil
}

// readF16 读取IEEE 754半精度浮点数并转为float32，拒绝NaN与Inf
// 返回: float32 转换后的单精度浮点值, error 非法数值或输入不足时返回错误
func (br *bitReader) readF16() (float32, error) {
	v, err := br.readBits(16)
	if err != nil {
		return 0, err
	}
	bits16 := uint16(v)
	if (bits16>>10)&0x1f == 0x1f {
		return 0, formatErr("bitstream", "F16 value is NaN or Inf")
	}
	return f16ToF32(bits16), nil
}

// zeroPadToByte 读取至下一个字节边界并校验填充比特全为零
// 返回: error 填充非零或输入不足时返回错误
func (br *bitReader) zeroPadToByte() error {
	if err := br.checkOverrun(); err != nil {
		return err
	}
	rem := br.bitPos() & 7
	if rem == 0 {
		return nil
	}
	pad, err := br.readBits(8 - rem)
	if err != nil {
		return err
	}
	if pad != 0 {
		return formatErr("bitstream", "non-zero padding bits")
	}
	return nil
}

// skipBits 跳过指定数量的比特并校验不超出码流末尾
// 入参: n 跳过的比特数
// 返回: error 超出剩余比特时返回错误
func (br *bitReader) skipBits(n uint64) error {
	if err := br.checkOverrun(); err != nil {
		return err
	}
	if n == 0 {
		return nil
	}
	if uint64(br.remainingBits()) < n {
		return formatErr("bitstream", "skipBits past end of bitstream")
	}
	if uint64(br.bits) >= n {
		br.consumeBits(int(n))
		return nil
	}
	n -= uint64(br.bits)
	br.buf = 0
	br.bits = 0
	br.bytePos += int(n / 8)
	rem := int(n & 7)
	br.refill()
	if rem > 0 {
		br.consumeBits(rem)
	}
	return nil
}

// byteOffset 返回当前比特位置向下取整后的字节偏移
// 返回: int 当前字节偏移量
func (br *bitReader) byteOffset() int {
	return br.bitPos() / 8
}

// readBytesAligned 在字节对齐位置直接切片读取指定长度字节并重置位缓存
// 入参: n 读取字节数
// 返回: []byte 切片视图, error 未字节对齐或数据不足时返回错误
func (br *bitReader) readBytesAligned(n int) ([]byte, error) {
	if err := br.checkOverrun(); err != nil {
		return nil, err
	}
	if n < 0 {
		return nil, formatErr("bitstream", "negative byte read length")
	}
	if br.bitPos()&7 != 0 {
		return nil, formatErr("bitstream", "unaligned byte read")
	}
	pos := br.byteOffset()
	if n > len(br.data)-pos {
		return nil, formatErr("bitstream", "unexpected end of bitstream")
	}
	out := br.data[pos : pos+n]
	br.bytePos = pos + n
	br.buf = 0
	br.bits = 0
	br.refill()
	return out, nil
}

// checkOverrun 校验此前预读或消费操作是否曾越过区段末尾
// 返回: error 发生越界读取时返回格式错误
func (br *bitReader) checkOverrun() error {
	if br.overrun > 0 {
		return formatErr("bitstream", "read past end of section")
	}
	return nil
}

// f16ToF32 将IEEE 754半精度浮点位模式转换为单精度float32
// 入参: bits 16位半精度浮点位模式
// 返回: float32 对应的单精度浮点值
func f16ToF32(bits uint16) float32 {
	sign := uint32(bits>>15) << 31
	exp := uint32((bits >> 10) & 0x1f)
	mant := uint32(bits & 0x3ff)
	if exp == 0 {
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		for (mant & 0x400) == 0 {
			mant <<= 1
			exp--
		}
		exp++
		mant &= 0x3ff
		return math.Float32frombits(sign | ((exp + 112) << 23) | (mant << 13))
	}
	if exp == 31 {
		return math.Float32frombits(sign | 0x7f800000 | (mant << 13))
	}
	return math.Float32frombits(sign | ((exp + 112) << 23) | (mant << 13))
}

// f32ToF16 将单精度float32按偶舍入转换为JXL头字段半精度浮点位模式，NaN归零且无穷大与溢出饱和至最大有限值
// 入参: v 单精度浮点值
// 返回: uint16 16位半精度浮点位模式
func f32ToF16(v float32) uint16 {
	return f32ToF16Bits(v, false)
}

// f32ToF16IEEE 将单精度float32按IEEE 754偶舍入规则转换为半精度浮点位模式并保留Inf与NaN
// 入参: v 单精度浮点值
// 返回: uint16 16位半精度浮点位模式
func f32ToF16IEEE(v float32) uint16 {
	return f32ToF16Bits(v, true)
}

// f32ToF16Bits 将单精度float32按偶舍入转换为16位半精度浮点位模式，ieee为真时保留Inf与NaN，否则NaN归零且溢出饱和至最大有限值
// 入参: v 单精度浮点值, ieee 是否保留IEEE 754无穷大与NaN编码
// 返回: uint16 16位半精度浮点位模式
func f32ToF16Bits(v float32, ieee bool) uint16 {
	bits := math.Float32bits(v)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xff)
	mant := bits & 0x7fffff
	overflow := sign | 0x7bff
	if ieee {
		overflow = sign | 0x7c00
	}
	if exp == 0xff {
		if mant != 0 {
			if !ieee {
				return 0
			}
			hm := uint16(mant >> 13)
			if hm == 0 {
				hm = 0x200
			}
			return sign | 0x7c00 | hm
		}
		return overflow
	}
	unbiased := exp - 127
	if unbiased > 15 {
		return overflow
	}
	if unbiased < -25 {
		return sign
	}
	if unbiased == -25 {
		if mant != 0 {
			return sign | 1
		}
		return sign
	}
	if unbiased < -14 {
		shift := uint(-14 - unbiased)
		m := (mant | 0x800000) >> (shift + 13)
		rem := (mant | 0x800000) & ((uint32(1) << (shift + 13)) - 1)
		half := uint32(1) << (shift + 12)
		if rem > half || (rem == half && (m&1) != 0) {
			m++
		}
		return sign | uint16(m)
	}
	hExp := uint16(unbiased + 15)
	hMant := uint16(mant >> 13)
	rem := mant & 0x1fff
	if rem > 0x1000 || (rem == 0x1000 && (hMant&1) != 0) {
		hMant++
		if hMant == 0x400 {
			hMant = 0
			hExp++
			if hExp >= 31 {
				return overflow
			}
		}
	}
	return sign | (hExp << 10) | hMant
}

// validateF16 校验单精度浮点值是否位于JXL半精度浮点可表示的有限值范围内（[-65504,65504]）
// 入参: v 待校验的单精度浮点值
// 返回: error 为NaN、无穷大或超出半精度范围时返回错误
func validateF16(v float32) error {
	fv := float64(v)
	if math.IsNaN(fv) || math.IsInf(fv, 0) || math.Abs(fv) > 65504.0 {
		return formatErr("bitstream", "F16 value out of finite range")
	}
	return nil
}

// unpackSigned 将JXL ZigZag编码的无符号整数还原为有符号32位整数
// 入参: v 无符号ZigZag编码值
// 返回: int32 还原后的有符号整数
func unpackSigned(v uint32) int32 {
	if v&1 == 0 {
		return int32(v >> 1)
	}
	return -int32((v >> 1) + 1)
}

// packSigned 将有符号32位整数按JXL ZigZag规则编码为无符号整数
// 入参: v 有符号整数
// 返回: uint32 无符号ZigZag编码值
func packSigned(v int32) uint32 {
	if v >= 0 {
		return uint32(v) << 1
	}
	return (uint32(-int64(v)) << 1) - 1
}

// newBitWriter 创建指定初始字节容量的比特流写入器
// 入参: capBytes 预分配字节容量
// 返回: *bitWriter 比特流写入器
func newBitWriter(capBytes int) *bitWriter {
	return &bitWriter{data: make([]byte, 0, capBytes)}
}

// writeBits 按小端位序将指定值的低n位写入比特流
// 入参: val 待写入的无符号整数, n 写入比特数
func (bw *bitWriter) writeBits(val uint64, n int) {
	if n == 0 {
		return
	}
	if n < 64 {
		val &= (uint64(1) << n) - 1
	}
	if n <= 56 {
		bw.buf |= val << bw.bits
		bw.bits += n
		for bw.bits >= 8 {
			bw.data = append(bw.data, byte(bw.buf))
			bw.buf >>= 8
			bw.bits -= 8
		}
		return
	}
	bw.writeBits(val, 32)
	bw.writeBits(val>>32, n-32)
}

// writeBool 将布尔值作为1比特写入比特流
// 入参: v 布尔值
func (bw *bitWriter) writeBool(v bool) {
	if v {
		bw.writeBits(1, 1)
	} else {
		bw.writeBits(0, 1)
	}
}

// writeU32 按JXL规范的U32四路分布编码写入无符号32位整数
// 入参: val 待写入数值, c0 第0路偏移常量, b0 第0路附加位宽, c1 第1路偏移常量, b1 第1路附加位宽, c2 第2路偏移常量, b2 第2路附加位宽, c3 第3路偏移常量, b3 第3路附加位宽
// 返回: error 数值无法落入任何分布区间时返回错误
func (bw *bitWriter) writeU32(val uint32, c0, b0, c1, b1, c2, b2, c3, b3 uint32) error {
	cs := [4]uint32{c0, c1, c2, c3}
	bs := [4]uint32{b0, b1, b2, b3}
	bestIdx := -1
	bestBits := uint32(64)
	var bestDiff uint64
	for i := range 4 {
		c := cs[i]
		b := bs[i]
		if b == 0 {
			if val == c {
				bw.writeBits(uint64(i), 2)
				return nil
			}
			continue
		}
		if val >= c {
			diff := uint64(val - c)
			if diff < (uint64(1)<<b) && b < bestBits {
				bestIdx = i
				bestBits = b
				bestDiff = diff
			}
		}
	}
	if bestIdx >= 0 {
		bw.writeBits(uint64(bestIdx), 2)
		bw.writeBits(bestDiff, int(bestBits))
		return nil
	}
	return formatErrf("bitstream", "value %d does not fit U32 distribution", val)
}

// writeU64 按JXL规范的U64变长编码写入无符号64位整数
// 入参: val 待写入的无符号64位整数
func (bw *bitWriter) writeU64(val uint64) {
	if val == 0 {
		bw.writeBits(0, 2)
		return
	}
	if val <= 16 {
		bw.writeBits(1, 2)
		bw.writeBits(val-1, 4)
		return
	}
	if val <= 272 {
		bw.writeBits(2, 2)
		bw.writeBits(val-17, 8)
		return
	}
	bw.writeBits(3, 2)
	bw.writeBits(val&0xfff, 12)
	val >>= 12
	for shift := uint(12); val > 0; shift += 8 {
		bw.writeBits(1, 1)
		if shift == 60 {
			bw.writeBits(val&0xf, 4)
			return
		}
		bw.writeBits(val&0xff, 8)
		val >>= 8
	}
	bw.writeBits(0, 1)
}

// writeEnum 按JXL规范的Enum编码写入不超过63的枚举值
// 入参: val 枚举值
// 返回: error 枚举值超过63时返回错误
func (bw *bitWriter) writeEnum(val uint32) error {
	if val > 63 {
		return formatErrf("bitstream", "enum value %d exceeds 63", val)
	}
	return bw.writeU32(val, 0, 0, 1, 0, 2, 4, 18, 6)
}

// writeF16 将单精度浮点数转为半精度位模式并写入16比特
// 入参: v 单精度浮点值
func (bw *bitWriter) writeF16(v float32) {
	bw.writeBits(uint64(f32ToF16(v)), 16)
}

// zeroPadToByte 以零比特填充当前不完整字节并刷新至输出缓冲
func (bw *bitWriter) zeroPadToByte() {
	if bw.bits > 0 {
		bw.data = append(bw.data, byte(bw.buf))
		bw.buf = 0
		bw.bits = 0
	}
}

// writeBytesAligned 零填充对齐至字节边界后追加原始字节切片
// 入参: b 待追加的字节切片
func (bw *bitWriter) writeBytesAligned(b []byte) {
	bw.zeroPadToByte()
	bw.data = append(bw.data, b...)
}

// appendBitWriter 将另一个bitWriter中已写入的全部字节与余位精确拼接到当前位流末尾
// 入参: src 待拼接的源位流写入器
func (bw *bitWriter) appendBitWriter(src *bitWriter) {
	for _, b := range src.data {
		bw.writeBits(uint64(b), 8)
	}
	if src.bits > 0 {
		bw.writeBits(src.buf, src.bits)
	}
}

// bytes 零填充对齐末尾字节并返回底层已写入的字节切片
// 返回: []byte 完整输出字节切片
func (bw *bitWriter) bytes() []byte {
	bw.zeroPadToByte()
	return bw.data
}

// readVarint 按ISO/IEC 18181-1 Annex C.1从字节切片解码最多9字节63位小端无符号变长整数
// 入参: b 源字节切片
// 返回: uint64 解码数值, int 消费字节数, error 数据截断或位宽超限时返回错误
func readVarint(b []byte) (uint64, int, error) {
	var val uint64
	for shift := uint(0); shift < 63; shift += 7 {
		idx := int(shift / 7)
		if idx >= len(b) {
			return 0, 0, formatErr("varint", "unexpected end of data")
		}
		c := b[idx]
		val |= uint64(c&0x7f) << shift
		if c < 0x80 {
			return val, idx + 1, nil
		}
	}
	return 0, 0, formatErr("varint", "varint exceeds 63 bits")
}

// readVarint63 按ISO/IEC 18181-2规范解码最多9字节63位规范化小端变长整数
// 入参: b 源字节切片
// 返回: uint64 解码数值, int 消费字节数, error 数据截断、位宽超限或非最短编码时返回错误
func readVarint63(b []byte) (uint64, int, error) {
	var val uint64
	for shift := uint(0); shift < 63; shift += 7 {
		idx := int(shift / 7)
		if idx >= len(b) {
			return 0, 0, formatErr("varint", "unexpected end of data")
		}
		c := b[idx]
		if idx > 0 && c == 0 {
			return 0, 0, formatErr("varint", "non-canonical varint")
		}
		val |= uint64(c&0x7f) << shift
		if c < 0x80 {
			return val, idx + 1, nil
		}
	}
	return 0, 0, formatErr("varint", "varint exceeds 63 bits")
}

// appendVarint 将无符号64位整数编码为小端LEB128变长字节并追加至目标切片
// 入参: dst 目标字节切片, v 待编码整数
// 返回: []byte 追加后的字节切片
func appendVarint(dst []byte, v uint64) []byte {
	for {
		c := byte(v & 0x7f)
		v >>= 7
		if v == 0 {
			return append(dst, c)
		}
		dst = append(dst, c|0x80)
	}
}
