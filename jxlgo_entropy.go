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
	"math/bits"
	"sort"
	"sync"
)

// ansLogTabSize、lz77WinSize、huffRootBits等常量定义ANS状态表规模、LZ77滑动窗口大小与哈夫曼根查找表位数
const (
	ansLogTabSize     = 12
	ansTabSize        = 1 << ansLogTabSize
	ansTabMask        = ansTabSize - 1
	ansSignature      = 0x130000
	lz77WinSize       = 1 << 20
	lz77WinMask       = lz77WinSize - 1
	huffRootBits      = 10
	huffRootSize      = 1 << huffRootBits
	huffRootMask      = huffRootSize - 1
	ansPoolMaxCl      = 256
	ansEncPoolMinBits = 8
	ansEncPoolMaxBits = 21
	ansEncPoolBuckets = ansEncPoolMaxBits - ansEncPoolMinBits + 1
	ansBitChunkMaxCap = 1 << ansEncPoolMaxBits
	lz77HashBits      = 15
	lz77HashSize      = 1 << lz77HashBits
	lz77PoolMinBits   = 10
	lz77PoolMaxBits   = 20
	lz77PoolBuckets   = lz77PoolMaxBits - lz77PoolMinBits + 1
)

// nLog2TabSize定义n*log2(n)预计算查找表长度
const nLog2TabSize = 4096

// ansTablePools、ansInvAliasPools、ansBitChunkPools、lz77HashPool、lz77WinPools与rawEncSymPools复用扁平ANS表、逆别名表、分桶编码位段栈及LZ77工作区
var (
	ansTablePools    [9]sync.Pool
	ansInvAliasPools [9]sync.Pool
	ansBitChunkPools [ansEncPoolBuckets]sync.Pool
	lz77HashPool     sync.Pool
	lz77WinPools     [lz77PoolBuckets]sync.Pool
	rawEncSymPools   [ansEncPoolBuckets]sync.Pool
)

// kCodeLengthCodeOrder、kSpecialDistances、ansLogCountLUT等表保存码长前缀解码顺序、LZ77二维距离偏移与ANS对数频次查找表
var (
	kCodeLengthCodeOrder    = [18]byte{1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15}
	kCodeLengthPrefixLength = [16]byte{2, 2, 2, 3, 2, 2, 2, 4, 2, 2, 2, 3, 2, 2, 2, 4}
	kCodeLengthPrefixValue  = [16]byte{0, 4, 3, 2, 0, 4, 3, 1, 0, 4, 3, 2, 0, 4, 3, 5}

	kSpecialDistances = [120][2]int32{
		{0, 1}, {1, 0}, {1, 1}, {-1, 1}, {0, 2}, {2, 0}, {1, 2}, {-1, 2}, {2, 1}, {-2, 1}, {2, 2},
		{-2, 2}, {0, 3}, {3, 0}, {1, 3}, {-1, 3}, {3, 1}, {-3, 1}, {2, 3}, {-2, 3}, {3, 2},
		{-3, 2}, {0, 4}, {4, 0}, {1, 4}, {-1, 4}, {4, 1}, {-4, 1}, {3, 3}, {-3, 3}, {2, 4},
		{-2, 4}, {4, 2}, {-4, 2}, {0, 5}, {3, 4}, {-3, 4}, {4, 3}, {-4, 3}, {5, 0}, {1, 5},
		{-1, 5}, {5, 1}, {-5, 1}, {2, 5}, {-2, 5}, {5, 2}, {-5, 2}, {4, 4}, {-4, 4}, {3, 5},
		{-3, 5}, {5, 3}, {-5, 3}, {0, 6}, {6, 0}, {1, 6}, {-1, 6}, {6, 1}, {-6, 1}, {2, 6},
		{-2, 6}, {6, 2}, {-6, 2}, {4, 5}, {-4, 5}, {5, 4}, {-5, 4}, {3, 6}, {-3, 6}, {6, 3},
		{-6, 3}, {0, 7}, {7, 0}, {1, 7}, {-1, 7}, {5, 5}, {-5, 5}, {7, 1}, {-7, 1}, {4, 6},
		{-4, 6}, {6, 4}, {-6, 4}, {2, 7}, {-2, 7}, {7, 2}, {-7, 2}, {3, 7}, {-3, 7}, {7, 3},
		{-7, 3}, {5, 6}, {-5, 6}, {6, 5}, {-6, 5}, {8, 0}, {4, 7}, {-4, 7}, {7, 4}, {-7, 4},
		{8, 1}, {8, 2}, {6, 6}, {-6, 6}, {8, 3}, {5, 7}, {-5, 7}, {7, 5}, {-7, 5}, {8, 4}, {6, 7},
		{-6, 7}, {7, 6}, {-7, 6}, {8, 5}, {7, 7}, {-7, 7}, {8, 6}, {8, 7},
	}

	ansLogCountCodes = [14]struct {
		code uint8
		bits uint8
	}{
		{0b10001, 5}, {0b1011, 4}, {0b1111, 4}, {0b0011, 4},
		{0b1001, 4}, {0b0111, 4}, {0b100, 3}, {0b010, 3},
		{0b101, 3}, {0b110, 3}, {0b000, 3}, {0b100001, 6},
		{0b0000001, 7}, {0b1000001, 7},
	}

	ansLogCountLUT = func() [128]struct {
		sym  uint8
		bits uint8
	} {
		var lut [128]struct {
			sym  uint8
			bits uint8
		}
		for s, c := range ansLogCountCodes {
			step := 1 << c.bits
			for i := int(c.code); i < 128; i += step {
				lut[i].sym = uint8(s)
				lut[i].bits = c.bits
			}
		}
		return lut
	}()
)

// nLog2TabOnce与nLog2Tab控制n*log2(n)只读查找表的懒初始化
var (
	nLog2TabOnce sync.Once
	nLog2Tab     *[nLog2TabSize]float64
)

// ansTableBuf 封装可池化复用的扁平ANS查找表切片缓冲
type ansTableBuf struct {
	data []uint32
}

// lz77WinBuf 封装可分桶池化复用的LZ77解码滑动窗口切片缓冲
type lz77WinBuf struct {
	data []uint32
}

// hybridUintConfig 表示JXL混合无符号整数编解码配置参数
type hybridUintConfig struct {
	splitExponent uint32
	split         uint32
	msbInToken    uint32
	lsbInToken    uint32
}

// lz77Params 表示熵流中的LZ77回溯复制参数
type lz77Params struct {
	enabled   bool
	minSymbol uint32
	minLength uint32
}

// huffEntry 表示哈夫曼解码查找表中的单个符号与码长表项
type huffEntry struct {
	sym  uint16
	bits uint8
}

// huffTable 表示支持两级查表的规范哈夫曼前缀码解码表
type huffTable struct {
	root    [huffRootSize]huffEntry
	sub     []huffEntry
	subBits []uint8
	subOff  []uint32
}

// entropyDecoder 表示支持前缀码、rANS及LZ77的JXL熵解码器
type entropyDecoder struct {
	numDist         int
	numClusters     int
	lz77            lz77Params
	lzDistCtx       int
	lzLenConf       hybridUintConfig
	clusters        []uint8
	configs         []hybridUintConfig
	usePrefix       bool
	logAlphabetSize uint32
	huff            []huffTable
	ansTable        []uint32
	ansBuf          *ansTableBuf
	ansSingle       []int16
	state           uint32
	stateInited     bool
	window          []uint32
	winBuf          *lz77WinBuf
	numToCopy       uint32
	copyPos         uint64
	numDecoded      uint64
	distMultiplier  uint32
}

// entropyFastReader 在解码热循环内寄存器化位流、rANS与LZ77滑动窗口状态以消除重复结构体访存与每符号长度判断
type entropyFastReader struct {
	ed           *entropyDecoder
	br           *bitReader
	data         []byte
	dataLen      int
	bytePos      int
	overrun      int
	buf          uint64
	bits         int
	state        uint32
	clusters     []uint8
	configs      []hybridUintConfig
	ansTable     []uint32
	huff         []huffTable
	lzWindow     []uint32
	lzWinMask    uint64
	lzNumToCopy  uint32
	lzMinSymbol  uint32
	lzCopyPos    uint64
	lzNumDecoded uint64
}

// entropyToken 表示待熵编码的上下文编号与无符号整数值对
type entropyToken struct {
	ctx uint16
	val uint32
}

// huffEncCode 表示单个符号的位反转哈夫曼编码字与位长
type huffEncCode struct {
	code uint16
	bits uint8
}

// ansBitChunk 表示rANS反向编码阶段暂存的位段值与有效位宽
type ansBitChunk struct {
	val  uint32
	bits uint8
}

// ansBitChunkBuf 包装rANS编码位段栈切片指针以避免sync.Pool装箱逃逸
type ansBitChunkBuf struct {
	data []ansBitChunk
}

// rawEncSymBuf 包装LZ77原始符号切片指针以避免sync.Pool装箱逃逸
type rawEncSymBuf struct {
	data []rawEncSym
}

// ansInvAliasBuf 封装可按聚类数分桶池化复用的扁平ANS逆别名映射表
type ansInvAliasBuf struct {
	data []uint16
}

// lz77HashBuf 封装带代际戳的LZ77三元组哈希表以O(1)复位替代整表清零
type lz77HashBuf struct {
	gen  uint32
	head [lz77HashSize]uint64
}

// ansEncSym 保存单个rANS符号的48位定点乘法逆元、归一化频次与扁平逆别名表偏移
type ansEncSym struct {
	rcp    uint64
	freq   uint32
	invOff uint32
}

// entropyEncoder 表示支持多流共享码表的哈夫曼与rANS熵编码器
type entropyEncoder struct {
	clusters    []uint8
	configs     []hybridUintConfig
	usePrefix   bool
	huffEnc     [][]huffEncCode
	ansLogAlp   uint8
	ansSyms     []ansEncSym
	invAlias    []uint16
	invAliasBuf *ansInvAliasBuf
}

// rawEncSym 表示LZ77匹配转换后的单个原始熵编码符号及其附加位
type rawEncSym struct {
	eb      uint32
	sym     uint16
	cluster uint8
	nb      uint8
}

// rawEncSymStreams 包装多流LZ77池化原始符号切片并在编码结束后归还rawEncSymPools复用
type rawEncSymStreams struct {
	streams [][]rawEncSym
	bufs    []*rawEncSymBuf
}

// ceilLog2 计算不小于log2(x)的最小非负整数
// 入参: x 待计算的无符号整数
// 返回: uint32 向上取整后的二进制对数值
func ceilLog2(x uint32) uint32 {
	if x <= 1 {
		return 0
	}
	return uint32(bits.Len32(x - 1))
}

// readHybridUintConfig 从位读取器解析混合无符号整数编码配置
// 入参: br 源位读取器, logAlphabetSize 字母表大小的对数位宽
// 返回: hybridUintConfig 解析得到的配置参数, error 读取或校验错误
func readHybridUintConfig(br *bitReader, logAlphabetSize uint32) (hybridUintConfig, error) {
	var cfg hybridUintConfig
	seBits := int(ceilLog2(logAlphabetSize + 1))
	se, err := br.readBits(seBits)
	if err != nil {
		return cfg, err
	}
	cfg.splitExponent = uint32(se)
	if cfg.splitExponent > logAlphabetSize {
		return cfg, formatErr("entropy", "split_exponent exceeds log_alphabet_size")
	}
	if cfg.splitExponent != logAlphabetSize {
		nbits := int(ceilLog2(cfg.splitExponent + 1))
		msb, err := br.readBits(nbits)
		if err != nil {
			return cfg, err
		}
		cfg.msbInToken = uint32(msb)
		if cfg.msbInToken > cfg.splitExponent {
			return cfg, formatErr("entropy", "msb_in_token exceeds split_exponent")
		}
		nbits = int(ceilLog2(cfg.splitExponent - cfg.msbInToken + 1))
		lsb, err := br.readBits(nbits)
		if err != nil {
			return cfg, err
		}
		cfg.lsbInToken = uint32(lsb)
		if cfg.msbInToken+cfg.lsbInToken > cfg.splitExponent {
			return cfg, formatErr("entropy", "msb_in_token + lsb_in_token exceeds split_exponent")
		}
	}
	cfg.split = 1 << cfg.splitExponent
	return cfg, nil
}

// writeHybridUintConfig 将混合无符号整数编码配置写入位写入器
// 入参: bw 目标位写入器, cfg 待写入的配置参数, logAlphabetSize 字母表大小的对数位宽
func writeHybridUintConfig(bw *bitWriter, cfg hybridUintConfig, logAlphabetSize uint32) {
	seBits := int(ceilLog2(logAlphabetSize + 1))
	bw.writeBits(uint64(cfg.splitExponent), seBits)
	if cfg.splitExponent != logAlphabetSize {
		nbits := int(ceilLog2(cfg.splitExponent + 1))
		bw.writeBits(uint64(cfg.msbInToken), nbits)
		nbits = int(ceilLog2(cfg.splitExponent - cfg.msbInToken + 1))
		bw.writeBits(uint64(cfg.lsbInToken), nbits)
	}
}

// readU8ANS 从位读取器读取JXL规范定义的变长U8整数
// 入参: br 源位读取器
// 返回: uint32 解码得到的无符号整数, error 读取错误
func readU8ANS(br *bitReader) (uint32, error) {
	b, err := br.readBits(1)
	if err != nil {
		return 0, err
	}
	if b == 0 {
		return 0, nil
	}
	n, err := br.readBits(3)
	if err != nil {
		return 0, err
	}
	if n == 0 {
		return 1, nil
	}
	v, err := br.readBits(int(n))
	if err != nil {
		return 0, err
	}
	return uint32(v) + (1 << n), nil
}

// writeU8ANS 将非负整数按JXL规范的变长U8格式写入位写入器
// 入参: bw 目标位写入器, v 待写入的无符号整数
func writeU8ANS(bw *bitWriter, v uint32) {
	if v == 0 {
		bw.writeBits(0, 1)
		return
	}
	bw.writeBits(1, 1)
	n := uint32(bits.Len32(v) - 1)
	bw.writeBits(uint64(n), 3)
	if n > 0 {
		bw.writeBits(uint64(v-(1<<n)), int(n))
	}
}

// buildHuffTable 根据各符号码长或单符号特例构建两级哈夫曼解码查找表
// 入参: lengths 各符号对应的哈夫曼码长数组, singleSym 单符号模式下的唯一符号值，非单符号时为-1
// 返回: huffTable 构建完成的哈夫曼解码表, error 码长非法或码树不完备错误
func buildHuffTable(lengths []uint8, singleSym int) (huffTable, error) {
	var ht huffTable
	if singleSym >= 0 {
		e := huffEntry{sym: uint16(singleSym), bits: 0}
		for i := range ht.root {
			ht.root[i] = e
		}
		return ht, nil
	}
	var blCount [16]uint32
	maxBits := 0
	for _, l := range lengths {
		if l > 15 {
			return ht, formatErr("entropy", "huffman code length exceeds 15")
		}
		if l > 0 {
			blCount[l]++
			if int(l) > maxBits {
				maxBits = int(l)
			}
		}
	}
	if maxBits == 0 {
		return ht, formatErr("entropy", "empty huffman table")
	}
	var nextCode [16]uint32
	var code uint32
	for b := 1; b <= 15; b++ {
		code = (code + blCount[b-1]) << 1
		nextCode[b] = code
	}
	if code+blCount[15] != (1 << 15) {
		return ht, formatErr("entropy", "incomplete or oversubscribed huffman code")
	}
	if maxBits > huffRootBits {
		ht.subBits = make([]uint8, huffRootSize)
		ht.subOff = make([]uint32, huffRootSize)
		var maxSub [huffRootSize]uint8
		var tmpCode [16]uint32
		copy(tmpCode[:], nextCode[:])
		for _, l := range lengths {
			if l == 0 {
				continue
			}
			c := tmpCode[l]
			tmpCode[l]++
			rev := bits.Reverse16(uint16(c)) >> (16 - l)
			if l > huffRootBits {
				rIdx := rev & huffRootMask
				if l-huffRootBits > maxSub[rIdx] {
					maxSub[rIdx] = l - huffRootBits
				}
			}
		}
		var totalSub uint32
		for rIdx := range huffRootSize {
			if maxSub[rIdx] > 0 {
				ht.subBits[rIdx] = maxSub[rIdx]
				ht.subOff[rIdx] = totalSub
				ht.root[rIdx] = huffEntry{sym: uint16(rIdx), bits: 0xff}
				totalSub += 1 << maxSub[rIdx]
			}
		}
		ht.sub = make([]huffEntry, totalSub)
	}
	for sym, l := range lengths {
		if l == 0 {
			continue
		}
		c := nextCode[l]
		nextCode[l]++
		rev := uint32(bits.Reverse16(uint16(c)) >> (16 - l))
		if l <= huffRootBits {
			step := uint32(1) << l
			e := huffEntry{sym: uint16(sym), bits: l}
			for i := rev; i < huffRootSize; i += step {
				ht.root[i] = e
			}
		} else {
			rIdx := rev & huffRootMask
			sb := ht.subBits[rIdx]
			off := ht.subOff[rIdx]
			subLen := l - huffRootBits
			subCode := rev >> huffRootBits
			step := uint32(1) << subLen
			subSize := uint32(1) << sb
			e := huffEntry{sym: uint16(sym), bits: subLen}
			for i := subCode; i < subSize; i += step {
				ht.sub[off+i] = e
			}
		}
	}
	return ht, nil
}

// readPrefixCode 从位读取器解析简单或复杂前缀码定义并构建哈夫曼解码表
// 入参: br 源位读取器, alphabetSize 当前分布的字母表大小
// 返回: huffTable 构建完成的哈夫曼解码表, error 读取或码表校验错误
func readPrefixCode(br *bitReader, alphabetSize int) (huffTable, error) {
	if alphabetSize == 1 {
		return buildHuffTable(nil, 0)
	}
	hskip, err := br.readBits(2)
	if err != nil {
		return huffTable{}, err
	}
	if hskip == 1 {
		nsymVal, err := br.readBits(2)
		if err != nil {
			return huffTable{}, err
		}
		nsym := int(nsymVal) + 1
		abits := int(ceilLog2(uint32(alphabetSize)))
		var syms [4]int
		for i := range nsym {
			s, err := br.readBits(abits)
			if err != nil {
				return huffTable{}, err
			}
			if int(s) >= alphabetSize {
				return huffTable{}, formatErr("entropy", "simple prefix symbol out of range")
			}
			for j := range i {
				if syms[j] == int(s) {
					return huffTable{}, formatErr("entropy", "duplicate symbol in simple prefix code")
				}
			}
			syms[i] = int(s)
		}
		if nsym == 1 {
			return buildHuffTable(nil, syms[0])
		}
		lengths := make([]uint8, alphabetSize)
		switch nsym {
		case 2:
			lengths[syms[0]] = 1
			lengths[syms[1]] = 1
		case 3:
			lengths[syms[0]] = 1
			lengths[syms[1]] = 2
			lengths[syms[2]] = 2
		case 4:
			ts, err := br.readBits(1)
			if err != nil {
				return huffTable{}, err
			}
			if ts == 0 {
				lengths[syms[0]] = 2
				lengths[syms[1]] = 2
				lengths[syms[2]] = 2
				lengths[syms[3]] = 2
			} else {
				lengths[syms[0]] = 1
				lengths[syms[1]] = 2
				lengths[syms[2]] = 3
				lengths[syms[3]] = 3
			}
		}
		return buildHuffTable(lengths, -1)
	}
	var clLengths [18]uint8
	space := 32
	numCodes := 0
	singleCL := -1
	for i := int(hskip); i < 18 && space > 0; i++ {
		idx := kCodeLengthCodeOrder[i]
		peek := br.peekBits(4)
		clLen := kCodeLengthPrefixLength[peek]
		clVal := kCodeLengthPrefixValue[peek]
		if _, err := br.readBits(int(clLen)); err != nil {
			return huffTable{}, err
		}
		clLengths[idx] = clVal
		if clVal != 0 {
			space -= 32 >> clVal
			numCodes++
			singleCL = int(idx)
			if space < 0 {
				return huffTable{}, formatErr("entropy", "oversubscribed code-length prefix code")
			}
		}
	}
	if numCodes == 0 || (numCodes != 1 && space != 0) {
		return huffTable{}, formatErr("entropy", "invalid code-length prefix code")
	}
	var clTable huffTable
	if numCodes == 1 {
		clTable, err = buildHuffTable(nil, singleCL)
	} else {
		clTable, err = buildHuffTable(clLengths[:], -1)
	}
	if err != nil {
		return huffTable{}, err
	}
	lengths := make([]uint8, alphabetSize)
	prevLen := uint8(8)
	repeat := 0
	repeatCodeLen := uint8(0)
	symSpace := 32768
	sym := 0
	for sym < alphabetSize && symSpace > 0 {
		code := clTable.decode(br)
		if err := br.checkOverrun(); err != nil {
			return huffTable{}, err
		}
		if code < 16 {
			repeat = 0
			lengths[sym] = uint8(code)
			sym++
			if code != 0 {
				prevLen = uint8(code)
				symSpace -= 32768 >> code
				if symSpace < 0 {
					return huffTable{}, formatErr("entropy", "oversubscribed prefix code")
				}
			}
		} else {
			extraBits := int(code - 14)
			newLen := uint8(0)
			if code == 16 {
				newLen = prevLen
			}
			if repeatCodeLen != newLen {
				repeat = 0
				repeatCodeLen = newLen
			}
			oldRepeat := repeat
			if repeat > 0 {
				if repeat > alphabetSize {
					return huffTable{}, formatErr("entropy", "prefix code repeat overflow")
				}
				repeat = (repeat - 2) << extraBits
			}
			v, err := br.readBits(extraBits)
			if err != nil {
				return huffTable{}, err
			}
			repeat += int(v) + 3
			delta := repeat - oldRepeat
			if delta <= 0 || delta > alphabetSize-sym {
				return huffTable{}, formatErr("entropy", "prefix code repeat exceeds alphabet")
			}
			if repeatCodeLen != 0 {
				for range delta {
					lengths[sym] = repeatCodeLen
					sym++
				}
				symSpace -= delta * (32768 >> repeatCodeLen)
				if symSpace < 0 {
					return huffTable{}, formatErr("entropy", "oversubscribed prefix code on repeat")
				}
			} else {
				sym += delta
			}
		}
	}
	if symSpace != 0 {
		return huffTable{}, formatErr("entropy", "incomplete complex prefix code")
	}
	return buildHuffTable(lengths, -1)
}

// readANSDistributionInto 从位读取器解析单个ANS概率分布并直接填充4096项紧凑扁平查找表
// 入参: br 源位读取器, logAlphabetSize 字母表大小的对数位宽, dstTable 长度为4096的目标查找表切片
// 返回: int16 单符号分布时的唯一符号值（否则为-1）, error 读取或分布校验错误
func readANSDistributionInto(br *bitReader, logAlphabetSize uint32, dstTable []uint32) (int16, error) {
	tableSize := 1 << logAlphabetSize
	var countsBuf [256]uint32
	counts := countsBuf[:tableSize]
	var alphabetSize int
	b1, err := br.readBool()
	if err != nil {
		return -1, err
	}
	if b1 {
		b2, err := br.readBool()
		if err != nil {
			return -1, err
		}
		if b2 {
			v1, err := readU8ANS(br)
			if err != nil {
				return -1, err
			}
			v2, err := readU8ANS(br)
			if err != nil {
				return -1, err
			}
			if v1 == v2 || int(v1) >= tableSize || int(v2) >= tableSize {
				return -1, formatErr("entropy", "invalid 2-symbol ANS distribution")
			}
			c1, err := br.readBits(12)
			if err != nil {
				return -1, err
			}
			counts[v1] = uint32(c1)
			counts[v2] = ansTabSize - uint32(c1)
			alphabetSize = 1 + int(max(v1, v2))
		} else {
			x, err := readU8ANS(br)
			if err != nil {
				return -1, err
			}
			if int(x) >= tableSize {
				return -1, formatErr("entropy", "invalid 1-symbol ANS distribution")
			}
			counts[x] = ansTabSize
			alphabetSize = 1 + int(x)
		}
	} else {
		flat, err := br.readBool()
		if err != nil {
			return -1, err
		}
		if flat {
			sz, err := readU8ANS(br)
			if err != nil {
				return -1, err
			}
			alphabetSize = int(sz) + 1
			if alphabetSize > tableSize {
				return -1, formatErr("entropy", "flat ANS alphabet exceeds table size")
			}
			base := uint32(ansTabSize / alphabetSize)
			rem := ansTabSize % alphabetSize
			for i := range alphabetSize {
				counts[i] = base
			}
			for i := range rem {
				counts[i]++
			}
		} else {
			var length uint32
			for length < 3 {
				b, err := br.readBool()
				if err != nil {
					return -1, err
				}
				if b {
					length++
				} else {
					break
				}
			}
			shiftExtra, err := br.readBits(int(length))
			if err != nil {
				return -1, err
			}
			shift := int(shiftExtra) + (1 << length) - 1
			if shift > 13 {
				return -1, formatErr("entropy", "ANS shift exceeds 13")
			}
			sz, err := readU8ANS(br)
			if err != nil {
				return -1, err
			}
			alphabetSize = int(sz) + 3
			if alphabetSize > tableSize {
				return -1, formatErr("entropy", "ANS alphabet size exceeds table size")
			}
			var logcountsBuf, sameBuf [256]int
			logcounts := logcountsBuf[:alphabetSize]
			same := sameBuf[:alphabetSize]
			omitLog := -1
			omitPos := -1
			for i := 0; i < alphabetSize; i++ {
				peek := br.peekBits(7)
				entry := ansLogCountLUT[peek]
				if _, err := br.readBits(int(entry.bits)); err != nil {
					return -1, err
				}
				lc := int(entry.sym)
				logcounts[i] = lc
				if lc == 13 {
					rle, err := readU8ANS(br)
					if err != nil {
						return -1, err
					}
					if i+int(rle)+3 >= alphabetSize {
						return -1, formatErr("entropy", "ANS RLE exceeds alphabet size")
					}
					same[i] = int(rle) + 5
					i += int(rle) + 3
					continue
				}
				if lc > omitLog {
					omitLog = lc
					omitPos = i
				}
			}
			if omitPos < 0 || (omitPos+1 < alphabetSize && logcounts[omitPos+1] == 13) {
				return -1, formatErr("entropy", "invalid ANS omit position")
			}
			var totalCount uint32
			var prev uint32
			numSame := 0
			for i := range alphabetSize {
				if same[i] != 0 {
					numSame = same[i] - 1
					if i > 0 {
						prev = counts[i-1]
					} else {
						prev = 0
					}
				}
				if numSame > 0 {
					counts[i] = prev
					numSame--
				} else {
					code := logcounts[i]
					if i == omitPos || code == 0 {
						continue
					}
					if code == 1 {
						counts[i] = 1
					} else {
						bitcount := min(max(0, shift-((12-code+1)>>1)), code-1)
						extra, err := br.readBits(bitcount)
						if err != nil {
							return -1, err
						}
						counts[i] = (1 << (code - 1)) + (uint32(extra) << (code - 1 - bitcount))
					}
				}
				totalCount += counts[i]
			}
			if totalCount >= ansTabSize {
				return -1, formatErr("entropy", "invalid ANS distribution total")
			}
			counts[omitPos] = ansTabSize - totalCount
		}
	}
	return buildAliasTableInto(counts, alphabetSize, logAlphabetSize, dstTable)
}

// buildAliasTableInto 根据归一化ANS符号频次直接构建4096项无分支紧凑扁平查找表
// 入参: counts 总和为4096的符号频次切片, alphabetSize 有效字母表大小, logAlphabetSize 字母表大小的对数位宽, dstTable 长度为4096的目标查找表
// 返回: int16 单符号分布时的唯一符号值（否则为-1）, error 分布为空或桶平衡失败错误
func buildAliasTableInto(counts []uint32, alphabetSize int, logAlphabetSize uint32, dstTable []uint32) (int16, error) {
	logBucketSize := ansLogTabSize - logAlphabetSize
	bucketSize := uint32(1) << logBucketSize
	bucketMask := bucketSize - 1
	tableSize := 1 << logAlphabetSize
	var symbolsBuf, offsetsBuf, cutoffsBuf [256]uint16
	symbols := symbolsBuf[:tableSize]
	offsets := offsetsBuf[:tableSize]
	cutoffs := cutoffsBuf[:tableSize]
	nonZeroCount := 0
	singleSym := 0
	for i := range alphabetSize {
		if counts[i] > 0 {
			nonZeroCount++
			singleSym = i
		}
	}
	if nonZeroCount == 0 {
		return -1, formatErr("entropy", "empty ANS distribution")
	}
	if nonZeroCount == 1 {
		base := uint32(singleSym) | ((ansTabSize - 1) << 20)
		_ = dstTable[ansTabSize-1]
		for idx := range ansTabSize {
			dstTable[idx] = base | (uint32(idx) << 8)
		}
		return int16(singleSym), nil
	}
	var overBuf, underBuf [256]int
	overfull := overBuf[:0]
	underfull := underBuf[:0]
	for i := range alphabetSize {
		c := counts[i]
		cutoffs[i] = uint16(c)
		symbols[i] = uint16(i)
		if c > bucketSize {
			overfull = append(overfull, i)
		} else if c < bucketSize {
			underfull = append(underfull, i)
		}
	}
	for i := alphabetSize; i < tableSize; i++ {
		cutoffs[i] = 0
		symbols[i] = uint16(i)
		underfull = append(underfull, i)
	}
	for len(overfull) > 0 {
		if len(underfull) == 0 {
			return -1, formatErr("entropy", "invalid ANS alias table balance")
		}
		o := overfull[len(overfull)-1]
		overfull = overfull[:len(overfull)-1]
		u := underfull[len(underfull)-1]
		underfull = underfull[:len(underfull)-1]
		by := bucketSize - uint32(cutoffs[u])
		cutoffs[o] -= uint16(by)
		symbols[u] = uint16(o)
		offsets[u] = cutoffs[o]
		if uint32(cutoffs[o]) < bucketSize {
			underfull = append(underfull, o)
		} else if uint32(cutoffs[o]) > bucketSize {
			overfull = append(overfull, o)
		}
	}
	for i := range tableSize {
		if uint32(cutoffs[i]) == bucketSize {
			symbols[i] = uint16(i)
			offsets[i] = 0
			cutoffs[i] = 0
		} else {
			offsets[i] -= cutoffs[i]
		}
	}
	_ = dstTable[ansTabSize-1]
	for idx := range ansTabSize {
		i := uint32(idx) >> logBucketSize
		pos := uint32(idx) & bucketMask
		var sym, off uint32
		if pos >= uint32(cutoffs[i]) {
			sym = uint32(symbols[i])
			off = uint32(offsets[i]) + pos
		} else {
			sym = i
			off = pos
		}
		dstTable[idx] = sym | (off << 8) | ((counts[sym] - 1) << 20)
	}
	return -1, nil
}

// readContextMap 从位读取器解析上下文到聚类的映射表并可选执行MTF逆变换
// 入参: br 源位读取器, numDist 上下文总数, allowLZ77 是否允许嵌套熵流启用LZ77
// 返回: []uint8 上下文到聚类的映射切片, int 聚类总数, error 读取或映射校验错误
func readContextMap(br *bitReader, numDist int, allowLZ77 bool) ([]uint8, int, error) {
	return readContextMapCtx(context.Background(), br, numDist, allowLZ77, Limits{MaxMemoryBytes: LimitsUnlimited}, 0)
}

// readContextMapCtx 在上下文取消与内存预算约束下解析上下文到聚类的映射表并可选执行MTF逆变换
// 入参: ctx 用于取消控制的上下文, br 源位读取器, numDist 上下文总数, allowLZ77 是否允许嵌套熵流启用LZ77, limits 资源上限配置, usedMem 已占用的内存字节数
// 返回: []uint8 上下文到聚类的映射切片, int 聚类总数, error 取消、超限或格式错误
func readContextMapCtx(ctx context.Context, br *bitReader, numDist int, allowLZ77 bool, limits Limits, usedMem uint64) ([]uint8, int, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, 0, err
	}
	if numDist <= 0 {
		return nil, 0, formatErr("entropy", "zero numDist in context map")
	}
	if numDist == 1 {
		return []uint8{0}, 1, nil
	}
	if uint64(numDist) > math.MaxUint64-usedMem {
		return nil, 0, limitErr("memory", normalizeLimits(limits).MaxMemoryBytes, math.MaxUint64, "entropy context map")
	}
	if err := checkLimitsMemory(limits, usedMem+uint64(numDist), "entropy context map"); err != nil {
		return nil, 0, err
	}
	clusters := make([]uint8, numDist)
	isSimple, err := br.readBool()
	if err != nil {
		return nil, 0, err
	}
	if isSimple {
		nbitsVal, err := br.readBits(2)
		if err != nil {
			return nil, 0, err
		}
		nbits := int(nbitsVal)
		for i := range numDist {
			if i&4095 == 0 {
				if err := ctx.Err(); err != nil {
					return nil, 0, err
				}
			}
			v, err := br.readBits(nbits)
			if err != nil {
				return nil, 0, err
			}
			clusters[i] = uint8(v)
		}
	} else {
		useMTF, err := br.readBool()
		if err != nil {
			return nil, 0, err
		}
		subDec, err := newEntropyDecoderInternalCtx(ctx, br, 1, allowLZ77 && numDist > 2, limits, usedMem+uint64(numDist))
		if err != nil {
			return nil, 0, err
		}
		defer subDec.release()
		for i := range numDist {
			if i&4095 == 0 {
				if err := ctx.Err(); err != nil {
					return nil, 0, err
				}
			}
			v, err := subDec.readUint(br, 0)
			if err != nil {
				return nil, 0, err
			}
			if v >= 256 {
				return nil, 0, formatErr("entropy", "cluster id exceeds 255")
			}
			clusters[i] = uint8(v)
		}
		if err := subDec.finish(br); err != nil {
			return nil, 0, err
		}
		if useMTF {
			var mtf [256]uint8
			for i := range 256 {
				mtf[i] = uint8(i)
			}
			for i := range numDist {
				if i&4095 == 0 {
					if err := ctx.Err(); err != nil {
						return nil, 0, err
					}
				}
				idx := int(clusters[i])
				val := mtf[idx]
				clusters[i] = val
				if idx != 0 {
					copy(mtf[1:idx+1], mtf[0:idx])
					mtf[0] = val
				}
			}
		}
	}
	var seen [256]bool
	maxCluster := 0
	distinct := 0
	for i, c := range clusters {
		if i&4095 == 0 {
			if err := ctx.Err(); err != nil {
				return nil, 0, err
			}
		}
		ci := int(c)
		if ci > maxCluster {
			maxCluster = ci
		}
		if !seen[ci] {
			seen[ci] = true
			distinct++
		}
	}
	numClusters := maxCluster + 1
	if numClusters > numDist || numClusters > 256 || distinct != numClusters {
		return nil, 0, formatErr("entropy", "invalid number of clusters")
	}
	return clusters, numClusters, nil
}

// newEntropyDecoder 从位读取器解析熵流头部并创建允许LZ77的熵解码器
// 入参: br 源位读取器, numDist 熵流上下文数量
// 返回: *entropyDecoder 初始化完成的熵解码器, error 解析错误
func newEntropyDecoder(br *bitReader, numDist int) (*entropyDecoder, error) {
	return newEntropyDecoderInternalCtx(context.Background(), br, numDist, true, Limits{MaxMemoryBytes: LimitsUnlimited}, 0)
}

// newEntropyDecoderCtx 在上下文取消与内存预算约束下解析熵流头部并创建允许LZ77的熵解码器
// 入参: ctx 用于取消控制的上下文, br 源位读取器, numDist 熵流上下文数量, limits 资源上限配置, usedMem 已占用的内存字节数
// 返回: *entropyDecoder 初始化完成的熵解码器, error 取消、超限或解析错误
func newEntropyDecoderCtx(ctx context.Context, br *bitReader, numDist int, limits Limits, usedMem uint64) (*entropyDecoder, error) {
	return newEntropyDecoderInternalCtx(ctx, br, numDist, true, limits, usedMem)
}

// newEntropyDecoderInternalCtx 在上下文取消与内存预算约束下解析LZ77配置、上下文映射与码表以构造熵解码器
// 入参: ctx 用于取消控制的上下文, br 源位读取器, numDist 熵流上下文数量, allowLZ77 是否允许启用LZ77压缩, limits 资源上限配置, usedMem 已占用的内存字节数
// 返回: *entropyDecoder 初始化完成的熵解码器, error 取消、超限或解析错误
func newEntropyDecoderInternalCtx(ctx context.Context, br *bitReader, numDist int, allowLZ77 bool, limits Limits, usedMem uint64) (*entropyDecoder, error) {
	ctx = normalizeContext(ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	ed := &entropyDecoder{numDist: numDist}
	lzEnabled, err := br.readBool()
	if err != nil {
		return nil, err
	}
	ed.lz77.enabled = lzEnabled
	if lzEnabled {
		if !allowLZ77 {
			return nil, formatErr("entropy", "LZ77 forbidden in nested small context map")
		}
		ed.lz77.minSymbol, err = br.readU32(224, 0, 512, 0, 4096, 0, 8, 15)
		if err != nil {
			return nil, err
		}
		ed.lz77.minLength, err = br.readU32(3, 0, 4, 0, 5, 2, 9, 8)
		if err != nil {
			return nil, err
		}
		ed.lzDistCtx = numDist
		numDist++
		ed.numDist = numDist
		ed.lzLenConf, err = readHybridUintConfig(br, 8)
		if err != nil {
			return nil, err
		}
	}
	clusters, numClusters, err := readContextMapCtx(ctx, br, numDist, true, limits, usedMem)
	if err != nil {
		return nil, err
	}
	ed.clusters = clusters
	ed.numClusters = numClusters
	curMem := usedMem + uint64(len(clusters))
	ed.usePrefix, err = br.readBool()
	if err != nil {
		return nil, err
	}
	if ed.usePrefix {
		ed.logAlphabetSize = 15
	} else {
		v, err := br.readBits(2)
		if err != nil {
			return nil, err
		}
		ed.logAlphabetSize = 5 + uint32(v)
	}
	ed.configs = make([]hybridUintConfig, numClusters)
	for i := range numClusters {
		ed.configs[i], err = readHybridUintConfig(br, ed.logAlphabetSize)
		if err != nil {
			return nil, err
		}
	}
	if ed.usePrefix {
		counts := make([]int, numClusters)
		for i := range numClusters {
			hasMore, err := br.readBool()
			if err != nil {
				return nil, err
			}
			if !hasMore {
				counts[i] = 1
			} else {
				n, err := br.readBits(4)
				if err != nil {
					return nil, err
				}
				extra, err := br.readBits(int(n))
				if err != nil {
					return nil, err
				}
				counts[i] = 1 + (1 << n) + int(extra)
				if counts[i] > 1<<15 {
					return nil, formatErr("entropy", "prefix alphabet size exceeds 32768")
				}
			}
		}
		baseHuffMem := uint64(numClusters) * (huffRootSize * 4)
		if err := checkLimitsMemory(limits, curMem+baseHuffMem, "entropy prefix tables"); err != nil {
			return nil, err
		}
		curMem += baseHuffMem
		ed.huff = make([]huffTable, numClusters)
		for i := range numClusters {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			ed.huff[i], err = readPrefixCode(br, counts[i])
			if err != nil {
				return nil, err
			}
			subBytes := uint64(len(ed.huff[i].sub))*4 + uint64(len(ed.huff[i].subBits)) + uint64(len(ed.huff[i].subOff))*4
			if subBytes > 0 {
				if err := checkLimitsMemory(limits, curMem+subBytes, "entropy prefix subtables"); err != nil {
					return nil, err
				}
				curMem += subBytes
			}
		}
	} else {
		ansBytes := uint64(numClusters)*ansTabSize*4 + uint64(numClusters)*2
		if err := checkLimitsMemory(limits, curMem+ansBytes, "entropy ANS tables"); err != nil {
			return nil, err
		}
		ed.ansBuf = getANSTableBuf(numClusters)
		ed.ansTable = ed.ansBuf.data[:numClusters*ansTabSize]
		ed.ansSingle = make([]int16, numClusters)
		for i := range numClusters {
			if err := ctx.Err(); err != nil {
				ed.release()
				return nil, err
			}
			ed.ansSingle[i], err = readANSDistributionInto(br, ed.logAlphabetSize, ed.ansTable[i<<ansLogTabSize:(i+1)<<ansLogTabSize])
			if err != nil {
				ed.release()
				return nil, err
			}
		}
	}
	return ed, nil
}

// getANSTableBuf 从分桶对象池获取或分配可容纳numClusters个4096项ANS分布的扁平缓冲
// 入参: numClusters 分布聚类数量
// 返回: *ansTableBuf 可用的扁平ANS缓冲指针
func getANSTableBuf(numClusters int) *ansTableBuf {
	need := numClusters * ansTabSize
	if numClusters > 0 && numClusters <= ansPoolMaxCl {
		idx := bits.Len(uint(numClusters - 1))
		if b, ok := ansTablePools[idx].Get().(*ansTableBuf); ok {
			if cap(b.data) >= need {
				b.data = b.data[:need]
				return b
			}
			ansTablePools[idx].Put(b)
		}
		capCl := 1 << idx
		return &ansTableBuf{data: make([]uint32, need, capCl*ansTabSize)}
	}
	return &ansTableBuf{data: make([]uint32, need)}
}

// getLZ77WinBuf 从分桶对象池获取或分配不少于minLen且为2的幂长度的LZ77滑动窗口缓冲
// 入参: minLen 所需最小窗口元素数量
// 返回: *lz77WinBuf 可用的LZ77窗口缓冲指针
func getLZ77WinBuf(minLen int) *lz77WinBuf {
	b := lz77PoolMinBits
	if minLen > 1<<lz77PoolMinBits {
		b = bits.Len(uint(minLen - 1))
		if b > lz77PoolMaxBits {
			b = lz77PoolMaxBits
		}
	}
	idx := b - lz77PoolMinBits
	capLen := 1 << b
	if wb, ok := lz77WinPools[idx].Get().(*lz77WinBuf); ok {
		wb.data = wb.data[:capLen]
		return wb
	}
	return &lz77WinBuf{data: make([]uint32, capLen)}
}

// putLZ77WinBuf 将LZ77滑动窗口缓冲按容量分桶归还对象池复用
// 入参: b 待归还的LZ77窗口缓冲指针
func putLZ77WinBuf(b *lz77WinBuf) {
	if b == nil {
		return
	}
	c := cap(b.data)
	if c < 1<<lz77PoolMinBits || c > 1<<lz77PoolMaxBits || c&(c-1) != 0 {
		return
	}
	idx := bits.TrailingZeros(uint(c)) - lz77PoolMinBits
	b.data = b.data[:c]
	lz77WinPools[idx].Put(b)
}

// readHybridUintValue 结合符号令牌与位流中的额外尾数位还原混合无符号整数
// 入参: br 源位读取器, cfg 混合无符号整数配置, token 已解码的符号令牌
// 返回: uint32 还原得到的32位无符号整数, error 读取或溢出错误
func readHybridUintValue(br *bitReader, cfg hybridUintConfig, token uint32) (uint32, error) {
	if token < cfg.split {
		return token, nil
	}
	n := cfg.splitExponent - cfg.msbInToken - cfg.lsbInToken + ((token - cfg.split) >> (cfg.msbInToken + cfg.lsbInToken))
	if n >= 32 {
		return 0, formatErr("entropy", "hybrid uint bit width >= 32")
	}
	low := token & ((1 << cfg.lsbInToken) - 1)
	t := token >> cfg.lsbInToken
	t &= (1 << cfg.msbInToken) - 1
	t |= 1 << cfg.msbInToken
	extra, err := br.readBits(int(n))
	if err != nil {
		return 0, err
	}
	res := ((uint64(t)<<n | extra) << cfg.lsbInToken) | uint64(low)
	if res >= (uint64(1) << 32) {
		return 0, formatErr("entropy", "hybrid uint overflow 32-bit")
	}
	return uint32(res), nil
}

// encodeHybridUintToken 将32位无符号整数按混合无符号整数配置拆分为令牌及附加位
// 入参: cfg 混合无符号整数配置, val 待编码的无符号整数
// 返回: uint16 符号令牌, uint8 附加位宽, uint32 附加位数值
func encodeHybridUintToken(cfg hybridUintConfig, val uint32) (uint16, uint8, uint32) {
	if val < cfg.split {
		return uint16(val), 0, 0
	}
	n := uint32(bits.Len32(val)) - 1
	low := val & ((1 << cfg.lsbInToken) - 1)
	msbShift := n - cfg.msbInToken
	msb := (val >> msbShift) & ((1 << cfg.msbInToken) - 1)
	extraBits := msbShift - cfg.lsbInToken
	extra := (val >> cfg.lsbInToken) & ((1 << extraBits) - 1)
	tok := cfg.split + ((n - cfg.splitExponent) << (cfg.msbInToken + cfg.lsbInToken)) + (msb << cfg.lsbInToken) + low
	return uint16(tok), uint8(extraBits), extra
}

// buildOptimalPrefixLengths 根据符号频次构建哈夫曼树并生成受最大码长约束的码长数组
// 入参: freqs 各符号出现频次切片, maxBits 允许的最大码长位数
// 返回: []uint8 各符号对应的码长切片
func buildOptimalPrefixLengths(freqs []uint64, maxBits int) []uint8 {
	n := len(freqs)
	lengths := make([]uint8, n)
	type node struct {
		freq  uint64
		sym   int
		left  int
		right int
	}
	active := make([]int, 0, n)
	nodes := make([]node, 0, n*2)
	for i, f := range freqs {
		if f > 0 {
			nodes = append(nodes, node{freq: f, sym: i, left: -1, right: -1})
			active = append(active, len(nodes)-1)
		}
	}
	if len(active) == 0 {
		return lengths
	}
	if len(active) == 1 {
		lengths[nodes[active[0]].sym] = 1
		return lengths
	}
	sort.Slice(active, func(i, j int) bool {
		if nodes[active[i]].freq != nodes[active[j]].freq {
			return nodes[active[i]].freq < nodes[active[j]].freq
		}
		return active[i] < active[j]
	})
	mergedQ := make([]int, 0, len(active))
	i1, i2 := 0, 0
	popMin := func() int {
		if i1 >= len(active) {
			v := mergedQ[i2]
			i2++
			return v
		}
		if i2 >= len(mergedQ) {
			v := active[i1]
			i1++
			return v
		}
		if nodes[active[i1]].freq <= nodes[mergedQ[i2]].freq {
			v := active[i1]
			i1++
			return v
		}
		v := mergedQ[i2]
		i2++
		return v
	}
	for (len(active)-i1)+(len(mergedQ)-i2) > 1 {
		a := popMin()
		b := popMin()
		nodes = append(nodes, node{freq: nodes[a].freq + nodes[b].freq, sym: -1, left: a, right: b})
		mergedQ = append(mergedQ, len(nodes)-1)
	}
	root := popMin()
	var walk func(idx, depth int)
	maxDepth := 0
	walk = func(idx, depth int) {
		nd := nodes[idx]
		if nd.sym >= 0 {
			lengths[nd.sym] = uint8(depth)
			if depth > maxDepth {
				maxDepth = depth
			}
			return
		}
		walk(nd.left, depth+1)
		walk(nd.right, depth+1)
	}
	walk(root, 0)
	if maxDepth > maxBits {
		limitPrefixLengths(lengths, freqs, maxBits)
	}
	return lengths
}

// limitPrefixLengths 将超出上限的哈夫曼码长截断至maxBits并按Kraft不等式重新平衡码长空间
// 入参: lengths 待就地调整的码长数组, freqs 各符号出现频次切片, maxBits 允许的最大码长位数
func limitPrefixLengths(lengths []uint8, freqs []uint64, maxBits int) {
	syms := make([]int, 0, len(lengths))
	for i, l := range lengths {
		if l > 0 {
			if int(l) > maxBits {
				lengths[i] = uint8(maxBits)
			}
			syms = append(syms, i)
		}
	}
	sort.Slice(syms, func(i, j int) bool {
		if freqs[syms[i]] != freqs[syms[j]] {
			return freqs[syms[i]] > freqs[syms[j]]
		}
		return syms[i] < syms[j]
	})
	maxSpace := 1 << maxBits
	used := 0
	for _, s := range syms {
		used += 1 << (maxBits - int(lengths[s]))
	}
	for used > maxSpace {
		changed := false
		for i := len(syms) - 1; i >= 0 && used > maxSpace; i-- {
			s := syms[i]
			if int(lengths[s]) < maxBits {
				used -= 1 << (maxBits - int(lengths[s]) - 1)
				lengths[s]++
				changed = true
			}
		}
		if !changed {
			break
		}
	}
	for used < maxSpace {
		changed := false
		for _, s := range syms {
			if lengths[s] > 1 {
				add := 1 << (maxBits - int(lengths[s]))
				if used+add <= maxSpace {
					used += add
					lengths[s]--
					changed = true
					break
				}
			}
		}
		if !changed {
			break
		}
	}
}

// buildCanonicalHuffEnc 根据符号码长数组生成位反转后的规范哈夫曼编码表
// 入参: lengths 各符号对应的码长数组
// 返回: []huffEncCode 规范哈夫曼编码表
func buildCanonicalHuffEnc(lengths []uint8) []huffEncCode {
	enc := make([]huffEncCode, len(lengths))
	var blCount [16]uint32
	nonZero := 0
	for _, l := range lengths {
		if l > 0 {
			blCount[l]++
			nonZero++
		}
	}
	if nonZero <= 1 {
		return enc
	}
	var nextCode [16]uint32
	var code uint32
	for b := 1; b <= 15; b++ {
		code = (code + blCount[b-1]) << 1
		nextCode[b] = code
	}
	for sym, l := range lengths {
		if l > 0 {
			c := nextCode[l]
			nextCode[l]++
			rev := bits.Reverse16(uint16(c)) >> (16 - l)
			enc[sym] = huffEncCode{code: rev, bits: l}
		}
	}
	return enc
}

// writePrefixCode 将哈夫曼码长数组按JXL简单或复杂前缀码格式写入位写入器
// 入参: bw 目标位写入器, lengths 各符号对应的码长数组, alphabetSize 字母表大小
func writePrefixCode(bw *bitWriter, lengths []uint8, alphabetSize int) {
	if alphabetSize <= 1 {
		return
	}
	var used []int
	for i := range alphabetSize {
		if lengths[i] > 0 {
			used = append(used, i)
		}
	}
	if len(used) <= 4 {
		abits := int(ceilLog2(uint32(alphabetSize)))
		if len(used) <= 1 {
			bw.writeBits(1, 2)
			bw.writeBits(0, 2)
			var sym uint64
			if len(used) == 1 {
				sym = uint64(used[0])
			}
			bw.writeBits(sym, abits)
			return
		}
		if len(used) == 2 {
			bw.writeBits(1, 2)
			bw.writeBits(1, 2)
			bw.writeBits(uint64(used[0]), abits)
			bw.writeBits(uint64(used[1]), abits)
			return
		}
		if len(used) == 3 {
			var s1 int
			var s2 []int
			for _, s := range used {
				if lengths[s] == 1 {
					s1 = s
				} else {
					s2 = append(s2, s)
				}
			}
			if len(s2) == 2 {
				bw.writeBits(1, 2)
				bw.writeBits(2, 2)
				bw.writeBits(uint64(s1), abits)
				bw.writeBits(uint64(s2[0]), abits)
				bw.writeBits(uint64(s2[1]), abits)
				return
			}
		}
		if len(used) == 4 {
			all2 := true
			for _, s := range used {
				if lengths[s] != 2 {
					all2 = false
					break
				}
			}
			if all2 {
				bw.writeBits(1, 2)
				bw.writeBits(3, 2)
				for _, s := range used {
					bw.writeBits(uint64(s), abits)
				}
				bw.writeBits(0, 1)
				return
			}
			var s1, s2 int
			var s3 []int
			c1, c2 := 0, 0
			for _, s := range used {
				switch lengths[s] {
				case 1:
					s1 = s
					c1++
				case 2:
					s2 = s
					c2++
				case 3:
					s3 = append(s3, s)
				}
			}
			if c1 == 1 && c2 == 1 && len(s3) == 2 {
				bw.writeBits(1, 2)
				bw.writeBits(3, 2)
				bw.writeBits(uint64(s1), abits)
				bw.writeBits(uint64(s2), abits)
				bw.writeBits(uint64(s3[0]), abits)
				bw.writeBits(uint64(s3[1]), abits)
				bw.writeBits(1, 1)
				return
			}
		}
	}
	var clTokens []uint8
	var clExtra []uint8
	var clExtraBits []uint8
	var clFreqs [18]uint64
	lastNonZero := alphabetSize - 1
	for lastNonZero > 0 && lengths[lastNonZero] == 0 {
		lastNonZero--
	}
	prevLen := uint8(8)
	for i := 0; i <= lastNonZero; {
		l := lengths[i]
		run := 1
		for i+run <= lastNonZero && lengths[i+run] == l {
			run++
		}
		if l == 0 && run >= 3 {
			x := run - 2
			var digits [16]uint8
			nd := 0
			for x > 0 {
				x--
				digits[nd] = uint8(x & 7)
				nd++
				x >>= 3
			}
			for j := nd - 1; j >= 0; j-- {
				clTokens = append(clTokens, 17)
				clExtra = append(clExtra, digits[j])
				clExtraBits = append(clExtraBits, 3)
				clFreqs[17]++
			}
			i += run
			continue
		}
		if l != 0 && l == prevLen && run >= 3 {
			x := run - 2
			var digits [16]uint8
			nd := 0
			for x > 0 {
				x--
				digits[nd] = uint8(x & 3)
				nd++
				x >>= 2
			}
			for j := nd - 1; j >= 0; j-- {
				clTokens = append(clTokens, 16)
				clExtra = append(clExtra, digits[j])
				clExtraBits = append(clExtraBits, 2)
				clFreqs[16]++
			}
			i += run
			continue
		}
		clTokens = append(clTokens, l)
		clExtra = append(clExtra, 0)
		clExtraBits = append(clExtraBits, 0)
		clFreqs[l]++
		if l != 0 {
			prevLen = l
		}
		i++
	}
	clLengths := buildOptimalPrefixLengths(clFreqs[:], 5)
	nonZeroCL := 0
	for _, l := range clLengths {
		if l > 0 {
			nonZeroCL++
		}
	}
	bw.writeBits(0, 2)
	clCodeBits := [6]struct {
		code uint8
		bits uint8
	}{
		{0b00, 2},
		{0b0111, 4},
		{0b011, 3},
		{0b10, 2},
		{0b01, 2},
		{0b1111, 4},
	}
	space := 32
	for i := range 18 {
		if space <= 0 {
			break
		}
		idx := kCodeLengthCodeOrder[i]
		v := clLengths[idx]
		c := clCodeBits[v]
		bw.writeBits(uint64(c.code), int(c.bits))
		if v != 0 {
			space -= 32 >> v
		}
	}
	var clEnc []huffEncCode
	if nonZeroCL > 1 {
		clEnc = buildCanonicalHuffEnc(clLengths)
	}
	for i, tok := range clTokens {
		if nonZeroCL > 1 {
			e := clEnc[tok]
			bw.writeBits(uint64(e.code), int(e.bits))
		}
		if clExtraBits[i] > 0 {
			bw.writeBits(uint64(clExtra[i]), int(clExtraBits[i]))
		}
	}
}

// encodeEntropyStreamPrefix 使用规范哈夫曼前缀码编码完整熵流头部与令牌载荷
// 入参: bw 目标位写入器, numDist 上下文数量, tokens 待编码令牌序列, clusters 上下文到聚类映射, configs 各聚类混合整数配置
func encodeEntropyStreamPrefix(bw *bitWriter, numDist int, tokens []entropyToken, clusters []uint8, configs []hybridUintConfig) {
	if numDist <= 0 {
		numDist = 1
	}
	if len(clusters) != numDist {
		clusters = make([]uint8, numDist)
	}
	numClusters := 1
	for _, c := range clusters {
		if int(c)+1 > numClusters {
			numClusters = int(c) + 1
		}
	}
	if len(configs) != numClusters {
		var maxVal uint32
		for _, t := range tokens {
			if t.val > maxVal {
				maxVal = t.val
			}
		}
		defCfg := defaultHybridUintConfig(maxVal)
		configs = make([]hybridUintConfig, numClusters)
		for i := range configs {
			configs[i] = defCfg
		}
	}
	bw.writeBool(false)
	writeContextMap(bw, clusters, numClusters)
	bw.writeBool(true)
	for i := range numClusters {
		writeHybridUintConfig(bw, configs[i], 15)
	}
	if numClusters == 1 {
		cfg0 := configs[0]
		var freqStack [256]uint64
		freq0 := freqStack[:]
		maxSym0 := 1
		for _, t := range tokens {
			tok, _, _ := encodeHybridUintToken(cfg0, t.val)
			ti := int(tok)
			if ti+1 > maxSym0 {
				maxSym0 = ti + 1
			}
			if ti >= len(freq0) {
				ns := len(freq0) * 2
				for ns <= ti {
					ns *= 2
				}
				nf := make([]uint64, ns)
				copy(nf, freq0)
				freq0 = nf
			}
			freq0[ti]++
		}
		if maxSym0 <= 1 {
			bw.writeBool(false)
		} else {
			bw.writeBool(true)
			n := uint32(bits.Len32(uint32(maxSym0-1)) - 1)
			bw.writeBits(uint64(n), 4)
			bw.writeBits(uint64(uint32(maxSym0-1)-(1<<n)), int(n))
		}
		lens := buildOptimalPrefixLengths(freq0[:maxSym0], 15)
		writePrefixCode(bw, lens, maxSym0)
		huff0 := buildCanonicalHuffEnc(lens)
		ee := entropyEncoder{
			clusters:  clusters,
			configs:   configs,
			usePrefix: true,
			huffEnc:   [][]huffEncCode{huff0},
		}
		ee.encodeStream(bw, tokens)
		return
	}
	maxSym := make([]int, numClusters)
	freqs := make([][]uint64, numClusters)
	for c := range numClusters {
		freqs[c] = make([]uint64, 256)
	}
	for _, t := range tokens {
		cl := clusters[t.ctx]
		tok, _, _ := encodeHybridUintToken(configs[cl], t.val)
		ti := int(tok)
		if ti+1 > maxSym[cl] {
			maxSym[cl] = ti + 1
		}
		if ti >= len(freqs[cl]) {
			ns := len(freqs[cl]) * 2
			for ns <= ti {
				ns *= 2
			}
			nf := make([]uint64, ns)
			copy(nf, freqs[cl])
			freqs[cl] = nf
		}
		freqs[cl][ti]++
	}
	for c := range numClusters {
		cnt := max(maxSym[c], 1)
		maxSym[c] = cnt
		if cnt <= 1 {
			bw.writeBool(false)
		} else {
			bw.writeBool(true)
			n := uint32(bits.Len32(uint32(cnt-1)) - 1)
			bw.writeBits(uint64(n), 4)
			bw.writeBits(uint64(uint32(cnt-1)-(1<<n)), int(n))
		}
	}
	huffEnc := make([][]huffEncCode, numClusters)
	for c := range numClusters {
		cnt := maxSym[c]
		lens := buildOptimalPrefixLengths(freqs[c][:cnt], 15)
		writePrefixCode(bw, lens, cnt)
		huffEnc[c] = buildCanonicalHuffEnc(lens)
	}
	ee := entropyEncoder{
		clusters:  clusters,
		configs:   configs,
		usePrefix: true,
		huffEnc:   huffEnc,
	}
	ee.encodeStream(bw, tokens)
}

// ansDivRecip 计算rANS归一化频次对应的48位定点乘法逆元，对全部32位无符号状态精确等价于整数除法
// 入参: freq 归一化符号频次（1至4096）
// 返回: uint64 预计算的48位定点乘法逆元
func ansDivRecip(freq uint32) uint64 {
	return ((uint64(1) << 48) + uint64(freq) - 1) / uint64(freq)
}

// ansDivMod 使用预计算48位定点乘法逆元无除法计算state/freq与state%freq
// 入参: state 32位无符号rANS状态, freq 归一化符号频次（1至4096）, rcp 对应的定点乘法逆元
// 返回: uint32 整数商, uint32 整数余数
func ansDivMod(state, freq uint32, rcp uint64) (uint32, uint32) {
	hi, _ := bits.Mul64(uint64(state)<<16, rcp)
	q := uint32(hi)
	return q, state - q*freq
}

// ansEncPoolBucket 计算给定期望容量在熵编码分桶缓冲池中的桶索引与标准桶容量
// 入参: capNeed 期望最小容量
// 返回: int 桶索引（超出上限返回-1）, int 对应桶容量
func ansEncPoolBucket(capNeed int) (int, int) {
	if capNeed > ansBitChunkMaxCap {
		return -1, capNeed
	}
	if capNeed <= 1<<ansEncPoolMinBits {
		return 0, 1 << ansEncPoolMinBits
	}
	b := bits.Len(uint(capNeed-1)) - ansEncPoolMinBits
	return b, 1 << (ansEncPoolMinBits + b)
}

// getANSBitChunkBuf 从分桶对象池获取容量不小于capNeed的rANS编码位段栈缓冲
// 入参: capNeed 期望的最小初始容量
// 返回: *ansBitChunkBuf 长度为0的可用位段栈缓冲指针
func getANSBitChunkBuf(capNeed int) *ansBitChunkBuf {
	bucket, allocCap := ansEncPoolBucket(capNeed)
	if bucket >= 0 {
		if b, ok := ansBitChunkPools[bucket].Get().(*ansBitChunkBuf); ok && cap(b.data) >= capNeed {
			b.data = b.data[:0]
			return b
		}
	}
	return &ansBitChunkBuf{data: make([]ansBitChunk, 0, allocCap)}
}

// putANSBitChunkBuf 将未超上限的rANS编码位段栈缓冲按实际容量归还对应分桶对象池
// 入参: b 待归还的位段栈缓冲指针
func putANSBitChunkBuf(b *ansBitChunkBuf) {
	if b == nil {
		return
	}
	c := cap(b.data)
	if c < 1<<ansEncPoolMinBits || c > ansBitChunkMaxCap {
		return
	}
	bucket := bits.Len(uint(c)) - 1 - ansEncPoolMinBits
	if bucket >= 0 && bucket < ansEncPoolBuckets {
		b.data = b.data[:0]
		ansBitChunkPools[bucket].Put(b)
	}
}

// getLZ77HashBuf 从对象池获取带代际戳的LZ77三元组哈希表
// 返回: *lz77HashBuf 可用的哈希表指针
func getLZ77HashBuf() *lz77HashBuf {
	if b, ok := lz77HashPool.Get().(*lz77HashBuf); ok {
		return b
	}
	return new(lz77HashBuf)
}

// putLZ77HashBuf 将带代际戳的LZ77三元组哈希表归还对象池
// 入参: b 待归还的哈希表指针
func putLZ77HashBuf(b *lz77HashBuf) {
	if b != nil {
		lz77HashPool.Put(b)
	}
}

// getANSInvAliasBuf 从按聚类数分桶的对象池获取容量不小于numClusters*4096的ANS逆别名表缓冲
// 入参: numClusters 聚类总数
// 返回: *ansInvAliasBuf 长度恰好为numClusters*4096的逆别名表缓冲指针
func getANSInvAliasBuf(numClusters int) *ansInvAliasBuf {
	need := numClusters * ansTabSize
	if numClusters <= ansPoolMaxCl {
		capCl := 1
		idx := 0
		for capCl < numClusters {
			capCl <<= 1
			idx++
		}
		if b, ok := ansInvAliasPools[idx].Get().(*ansInvAliasBuf); ok && cap(b.data) >= need {
			b.data = b.data[:need]
			return b
		}
		return &ansInvAliasBuf{data: make([]uint16, need, capCl*ansTabSize)}
	}
	return &ansInvAliasBuf{data: make([]uint16, need)}
}

// putANSInvAliasBuf 将未超上限的ANS逆别名表缓冲归还对应分桶对象池
// 入参: b 待归还的逆别名表缓冲指针
func putANSInvAliasBuf(b *ansInvAliasBuf) {
	if b == nil {
		return
	}
	capCl := cap(b.data) >> ansLogTabSize
	if capCl > 0 && capCl <= ansPoolMaxCl && (capCl&(capCl-1)) == 0 {
		idx := bits.Len(uint(capCl - 1))
		b.data = b.data[:capCl*ansTabSize]
		ansInvAliasPools[idx].Put(b)
	}
}

// getRawEncSymBuf 从分桶对象池获取容量不小于capNeed的LZ77原始符号切片缓冲
// 入参: capNeed 期望的最小初始容量
// 返回: *rawEncSymBuf 长度为0的可用原始符号缓冲指针
func getRawEncSymBuf(capNeed int) *rawEncSymBuf {
	bucket, allocCap := ansEncPoolBucket(capNeed)
	if bucket >= 0 {
		if b, ok := rawEncSymPools[bucket].Get().(*rawEncSymBuf); ok && cap(b.data) >= capNeed {
			b.data = b.data[:0]
			return b
		}
	}
	return &rawEncSymBuf{data: make([]rawEncSym, 0, allocCap)}
}

// putRawEncSymBuf 将未超上限的LZ77原始符号切片缓冲按实际容量归还对应分桶对象池
// 入参: b 待归还的原始符号缓冲指针
func putRawEncSymBuf(b *rawEncSymBuf) {
	if b == nil {
		return
	}
	c := cap(b.data)
	if c < 1<<ansEncPoolMinBits || c > ansBitChunkMaxCap {
		return
	}
	bucket := bits.Len(uint(c)) - 1 - ansEncPoolMinBits
	if bucket >= 0 && bucket < ansEncPoolBuckets {
		b.data = b.data[:0]
		rawEncSymPools[bucket].Put(b)
	}
}

// normalizeANSCountsInto 将原始符号频次按比例归一化为总和恰好为4096的ANS频次表并写入目标切片
// 入参: freqs 各符号原始出现频次, counts 长度不小于maxAlpha的目标频次切片, maxAlpha 允许的最大字母表容量
// 返回: int 有效字母表大小
func normalizeANSCountsInto(freqs []uint64, counts []uint32, maxAlpha int) int {
	clear(counts[:maxAlpha])
	var total uint64
	nonZero := 0
	lastSym := 0
	for i := range min(len(freqs), maxAlpha) {
		if freqs[i] > 0 {
			total += freqs[i]
			nonZero++
			lastSym = i
		}
	}
	if nonZero == 0 {
		counts[0] = ansTabSize
		return 1
	}
	if nonZero == 1 {
		counts[lastSym] = ansTabSize
		return lastSym + 1
	}
	alphabetSize := lastSym + 1
	var sum uint32
	for i := range alphabetSize {
		if freqs[i] > 0 {
			c := uint32((freqs[i] * uint64(ansTabSize)) / total)
			if c == 0 {
				c = 1
			}
			counts[i] = c
			sum += c
		}
	}
	for sum > ansTabSize {
		best := -1
		for i := range alphabetSize {
			if counts[i] > 1 && (best < 0 || counts[i] > counts[best]) {
				best = i
			}
		}
		if best < 0 {
			break
		}
		counts[best]--
		sum--
	}
	for sum < ansTabSize {
		best := -1
		for i := range alphabetSize {
			if freqs[i] > 0 && (best < 0 || freqs[i]*uint64(counts[best]) > freqs[best]*uint64(counts[i])) {
				best = i
			}
		}
		if best < 0 {
			counts[0] += ansTabSize - sum
			break
		}
		counts[best]++
		sum++
	}
	return alphabetSize
}

// buildFlatANSEncoderTables 写入全部聚类的ANS概率分布并构建扁平化定点逆元与池化逆别名查找表
// 入参: bw 目标位写入器, freqs 各聚类原始频次切片, numClusters 聚类总数, logAlpha 字母表对数位宽
// 返回: []ansEncSym 扁平符号逆元与偏移表, []uint16 连续逆别名映射表, *ansInvAliasBuf 池化逆别名表容器, error 别名表构建错误
func buildFlatANSEncoderTables(bw *bitWriter, freqs [][]uint64, numClusters int, logAlpha uint32) ([]ansEncSym, []uint16, *ansInvAliasBuf, error) {
	maxAlpha := 1 << logAlpha
	syms := make([]ansEncSym, numClusters*maxAlpha)
	invBuf := getANSInvAliasBuf(numClusters)
	invAlias := invBuf.data
	var countsBuf [256]uint32
	var aliasTbl [ansTabSize]uint32
	for c := range numClusters {
		alphaSz := normalizeANSCountsInto(freqs[c], countsBuf[:], maxAlpha)
		writeANSDistribution(bw, countsBuf[:maxAlpha], alphaSz)
		if _, err := buildAliasTableInto(countsBuf[:maxAlpha], alphaSz, logAlpha, aliasTbl[:]); err != nil {
			putANSInvAliasBuf(invBuf)
			return nil, nil, nil, err
		}
		symBase := c << logAlpha
		invOff := uint32(c * ansTabSize)
		for s := range alphaSz {
			cnt := countsBuf[s]
			if cnt > 0 {
				syms[symBase+s] = ansEncSym{
					rcp:    ansDivRecip(cnt),
					freq:   cnt,
					invOff: invOff,
				}
				invOff += cnt
			}
		}
		for x := range ansTabSize {
			e := aliasTbl[x]
			sym := int(e & 0xff)
			pos := (e >> 8) & ansTabMask
			invAlias[syms[symBase+sym].invOff+pos] = uint16(x)
		}
	}
	return syms, invAlias, invBuf, nil
}

// writeANSDistribution 将单个归一化ANS概率分布按JXL语法写入位写入器
// 入参: bw 目标位写入器, counts 总和为4096的符号频次切片, alphabetSize 有效字母表大小
func writeANSDistribution(bw *bitWriter, counts []uint32, alphabetSize int) {
	var nonZero []int
	for i := range alphabetSize {
		if counts[i] > 0 {
			nonZero = append(nonZero, i)
		}
	}
	if len(nonZero) == 1 {
		bw.writeBool(true)
		bw.writeBool(false)
		writeU8ANS(bw, uint32(nonZero[0]))
		return
	}
	if len(nonZero) == 2 {
		bw.writeBool(true)
		bw.writeBool(true)
		v1, v2 := nonZero[0], nonZero[1]
		writeU8ANS(bw, uint32(v1))
		writeU8ANS(bw, uint32(v2))
		bw.writeBits(uint64(counts[v1]), 12)
		return
	}
	isFlat := len(nonZero) == alphabetSize
	if isFlat {
		baseCnt := ansTabSize / uint32(alphabetSize)
		remCnt := ansTabSize % uint32(alphabetSize)
		for i := range alphabetSize {
			want := baseCnt
			if uint32(i) < remCnt {
				want++
			}
			if counts[i] != want {
				isFlat = false
				break
			}
		}
	}
	if isFlat {
		bw.writeBool(false)
		bw.writeBool(true)
		writeU8ANS(bw, uint32(alphabetSize-1))
		return
	}
	bw.writeBool(false)
	bw.writeBool(false)
	bw.writeBits(0b111, 3)
	bw.writeBits(5, 3)
	writeU8ANS(bw, uint32(alphabetSize-3))
	logcounts := make([]int, alphabetSize)
	omitLog := -1
	omitPos := 0
	for i := range alphabetSize {
		c := counts[i]
		lc := 0
		if c > 0 {
			lc = bits.Len32(c)
		}
		logcounts[i] = lc
		if lc > omitLog {
			omitLog = lc
			omitPos = i
		}
	}
	for i := 0; i < alphabetSize; i++ {
		if i > 0 && i-1 != omitPos && counts[i] == 0 && counts[i-1] == 0 {
			run := 0
			for i+run < alphabetSize && counts[i+run] == 0 && run < 259 {
				run++
			}
			if run >= 4 {
				bw.writeBits(uint64(ansLogCountCodes[13].code), int(ansLogCountCodes[13].bits))
				writeU8ANS(bw, uint32(run-4))
				i += run - 1
				continue
			}
		}
		lc := logcounts[i]
		bw.writeBits(uint64(ansLogCountCodes[lc].code), int(ansLogCountCodes[lc].bits))
	}
	for i := range alphabetSize {
		if i == omitPos {
			continue
		}
		lc := logcounts[i]
		if lc >= 2 {
			bw.writeBits(uint64(counts[i]-(1<<(lc-1))), lc-1)
		}
	}
}

// writeContextMap 将上下文到聚类映射表以简单位打包或MTF前缀码形式写入位写入器
// 入参: bw 目标位写入器, clusters 上下文到聚类映射切片, numClusters 聚类总数
func writeContextMap(bw *bitWriter, clusters []uint8, numClusters int) {
	numDist := len(clusters)
	if numDist <= 1 {
		return
	}
	if numClusters <= 8 && numDist <= 32 {
		bw.writeBool(true)
		nbits := uint32(0)
		if numClusters > 1 {
			nbits = ceilLog2(uint32(numClusters))
		}
		bw.writeBits(uint64(nbits), 2)
		for _, c := range clusters {
			bw.writeBits(uint64(c), int(nbits))
		}
		return
	}
	bw.writeBool(false)
	bw.writeBool(true)
	var mtf [256]uint8
	for i := range 256 {
		mtf[i] = uint8(i)
	}
	var tokStack [512]entropyToken
	var tokens []entropyToken
	if numDist <= len(tokStack) {
		tokens = tokStack[:numDist]
	} else {
		tb := getModTokenBuf(numDist)
		defer putModTokenBuf(tb)
		tokens = tb.data
	}
	for i, v := range clusters {
		idx := 0
		for mtf[idx] != v {
			idx++
		}
		tokens[i] = entropyToken{ctx: 0, val: uint32(idx)}
		if idx != 0 {
			copy(mtf[1:idx+1], mtf[0:idx])
			mtf[0] = v
		}
	}
	cfg := []hybridUintConfig{{splitExponent: 4, split: 16, msbInToken: 0, lsbInToken: 0}}
	encodeEntropyStreamPrefix(bw, 1, tokens, []uint8{0}, cfg)
}

// buildAndWriteEntropyEncoder 统计多条令牌流频次、写入熵流头部码表并构建可复用熵编码器
// 入参: bw 目标位写入器, numDist 上下文数量, clusters 上下文到聚类映射, streams 参与联合统计的多条令牌流, configs 各聚类混合整数配置, preferANS 是否优先采用rANS编码
// 返回: *entropyEncoder 构建完成的熵编码器, error 构建或别名表生成错误
func buildAndWriteEntropyEncoder(bw *bitWriter, numDist int, clusters []uint8, streams [][]entropyToken, configs []hybridUintConfig, preferANS bool) (*entropyEncoder, error) {
	if numDist <= 0 {
		numDist = 1
	}
	if len(clusters) != numDist {
		clusters = make([]uint8, numDist)
	}
	numClusters := 1
	for _, c := range clusters {
		if int(c)+1 > numClusters {
			numClusters = int(c) + 1
		}
	}
	if len(configs) != numClusters {
		var maxVal uint32
		for _, st := range streams {
			for _, t := range st {
				if t.val > maxVal {
					maxVal = t.val
				}
			}
		}
		defCfg := defaultHybridUintConfig(maxVal)
		configs = make([]hybridUintConfig, numClusters)
		for i := range configs {
			configs[i] = defCfg
		}
	}
	maxSym := make([]int, numClusters)
	globalMaxSym := 0
	freqs := make([][]uint64, numClusters)
	for c := range numClusters {
		freqs[c] = make([]uint64, 256)
	}
	for _, st := range streams {
		for _, t := range st {
			cl := clusters[t.ctx]
			tok, _, _ := encodeHybridUintToken(configs[cl], t.val)
			ti := int(tok)
			if ti+1 > maxSym[cl] {
				maxSym[cl] = ti + 1
			}
			if ti+1 > globalMaxSym {
				globalMaxSym = ti + 1
			}
			if ti >= len(freqs[cl]) {
				ns := len(freqs[cl]) * 2
				for ns <= ti {
					ns *= 2
				}
				nf := make([]uint64, ns)
				copy(nf, freqs[cl])
				freqs[cl] = nf
			}
			freqs[cl][ti]++
		}
	}
	logAlpha := uint32(5)
	for logAlpha < 8 && (1<<logAlpha) < globalMaxSym {
		logAlpha++
	}
	for i := range numClusters {
		if configs[i].splitExponent > logAlpha && configs[i].splitExponent <= 8 {
			logAlpha = configs[i].splitExponent
		}
	}
	maxAlpha := 1 << logAlpha
	useANS := preferANS
	for i := range numClusters {
		if configs[i].splitExponent > 8 || maxSym[i] > maxAlpha {
			useANS = false
			break
		}
	}
	for c := range numClusters {
		sz := maxSym[c]
		if sz < 1 {
			sz = 1
		}
		if useANS && sz < maxAlpha {
			sz = maxAlpha
		}
		if len(freqs[c]) < sz {
			nf := make([]uint64, sz)
			copy(nf, freqs[c])
			freqs[c] = nf
		} else {
			freqs[c] = freqs[c][:sz]
		}
	}
	bw.writeBool(false)
	writeContextMap(bw, clusters, numClusters)
	ee := &entropyEncoder{
		clusters:  clusters,
		configs:   configs,
		usePrefix: !useANS,
	}
	if !useANS {
		bw.writeBool(true)
		for i := range numClusters {
			writeHybridUintConfig(bw, configs[i], 15)
		}
		for c := range numClusters {
			cnt := maxSym[c]
			if cnt < 1 {
				cnt = 1
			}
			if cnt <= 1 {
				bw.writeBool(false)
			} else {
				bw.writeBool(true)
				n := uint32(bits.Len32(uint32(cnt-1)) - 1)
				bw.writeBits(uint64(n), 4)
				bw.writeBits(uint64(uint32(cnt-1)-(1<<n)), int(n))
			}
		}
		ee.huffEnc = make([][]huffEncCode, numClusters)
		for c := range numClusters {
			cnt := maxSym[c]
			if cnt < 1 {
				cnt = 1
			}
			lens := buildOptimalPrefixLengths(freqs[c][:cnt], 15)
			writePrefixCode(bw, lens, cnt)
			ee.huffEnc[c] = buildCanonicalHuffEnc(lens)
		}
		return ee, nil
	}
	bw.writeBool(false)
	bw.writeBits(uint64(logAlpha-5), 2)
	for i := range numClusters {
		writeHybridUintConfig(bw, configs[i], logAlpha)
	}
	syms, invAlias, invBuf, err := buildFlatANSEncoderTables(bw, freqs, numClusters, logAlpha)
	if err != nil {
		return nil, err
	}
	ee.ansLogAlp = uint8(logAlpha)
	ee.ansSyms = syms
	ee.invAlias = invAlias
	ee.invAliasBuf = invBuf
	return ee, nil
}

// encodeEntropyStreamANS 优先采用rANS模式编码单条熵流头部与令牌载荷
// 入参: bw 目标位写入器, numDist 上下文数量, tokens 待编码令牌序列, clusters 上下文到聚类映射, configs 各聚类混合整数配置
// 返回: error 编码错误
func encodeEntropyStreamANS(bw *bitWriter, numDist int, tokens []entropyToken, clusters []uint8, configs []hybridUintConfig) error {
	ee, err := buildAndWriteEntropyEncoder(bw, numDist, clusters, [][]entropyToken{tokens}, configs, true)
	if err != nil {
		return err
	}
	defer ee.release()
	ee.encodeStream(bw, tokens)
	return nil
}

// buildLZ77SpecialDistMap 按二维行跨度构建特殊距离到索引的O(1)反向查找表
// 入参: distMultiplier 二维距离行跨度乘数
// 返回: map[int64]uint32 特殊距离到索引映射表
func buildLZ77SpecialDistMap(distMultiplier uint32) map[int64]uint32 {
	if distMultiplier == 0 {
		return nil
	}
	m := make(map[int64]uint32, 120)
	for idx := range 120 {
		sd := kSpecialDistances[idx]
		cand := int64(sd[0]) + int64(distMultiplier)*int64(sd[1])
		if cand < 1 {
			cand = 1
		}
		if _, exists := m[cand]; !exists {
			m[cand] = uint32(idx)
		}
	}
	return m
}

// encodeLZ77DistCode 将回溯距离映射为JXL特殊二维距离索引或线性距离编码值
// 入参: d 回溯距离, distMultiplier 二维距离行跨度乘数, specialMap 预构建的特殊距离查找表
// 返回: uint32 编码后的距离符号值
func encodeLZ77DistCode(d uint32, distMultiplier uint32, specialMap map[int64]uint32) uint32 {
	if distMultiplier == 0 {
		return d - 1
	}
	if idx, ok := specialMap[int64(d)]; ok {
		return idx
	}
	return d + 119
}

// encodeEntropyStreamLZ77 尝试启用LZ77回溯压缩并结合rANS或前缀码编码令牌流，收益不足时回退普通熵编码
// 入参: bw 目标位写入器, numDist 上下文数量, tokens 待编码令牌序列, clusters 上下文到聚类映射, configs 各聚类混合整数配置, distMultiplier 二维距离行跨度乘数, preferANS 是否优先采用rANS编码
// 返回: error 编码错误
func encodeEntropyStreamLZ77(bw *bitWriter, numDist int, tokens []entropyToken, clusters []uint8, configs []hybridUintConfig, distMultiplier uint32, preferANS bool) error {
	if len(tokens) < 32 {
		if preferANS {
			return encodeEntropyStreamANS(bw, numDist, tokens, clusters, configs)
		}
		encodeEntropyStreamPrefix(bw, numDist, tokens, clusters, configs)
		return nil
	}
	if numDist <= 0 {
		numDist = 1
	}
	if len(clusters) != numDist {
		clusters = make([]uint8, numDist)
	}
	numClusters := 1
	for _, c := range clusters {
		if int(c)+1 > numClusters {
			numClusters = int(c) + 1
		}
	}
	if numClusters >= 255 {
		if preferANS {
			return encodeEntropyStreamANS(bw, numDist, tokens, clusters, configs)
		}
		encodeEntropyStreamPrefix(bw, numDist, tokens, clusters, configs)
		return nil
	}
	if len(configs) != numClusters {
		var maxVal uint32
		for _, t := range tokens {
			if t.val > maxVal {
				maxVal = t.val
			}
		}
		defCfg := defaultHybridUintConfig(maxVal)
		configs = make([]hybridUintConfig, numClusters)
		for i := range configs {
			configs[i] = defCfg
		}
	}
	minSymbol := uint32(224)
	const minLength = uint32(3)
	lzLenConf := hybridUintConfig{splitExponent: 4, split: 16, msbInToken: 1, lsbInToken: 0}
	distConf := hybridUintConfig{splitExponent: 4, split: 16, msbInToken: 1, lsbInToken: 0}
	var maxTok uint32
	var maxTokenVal uint32
	for _, t := range tokens {
		if t.val > maxTokenVal {
			maxTokenVal = t.val
		}
		cl := clusters[t.ctx]
		tok, _, _ := encodeHybridUintToken(configs[cl], t.val)
		if uint32(tok) > maxTok {
			maxTok = uint32(tok)
		}
	}
	if maxTok >= 256 {
		if preferANS {
			return encodeEntropyStreamANS(bw, numDist, tokens, clusters, configs)
		}
		encodeEntropyStreamPrefix(bw, numDist, tokens, clusters, configs)
		return nil
	}
	origConfigs := configs
	if maxTok >= minSymbol && preferANS {
		tightMSB := uint32(1)
		maxTightTok := uint32(65)
		if maxTokenVal >= 1<<30 {
			tightMSB = 2
			maxTightTok = 123
		}
		tightCfgs := make([]hybridUintConfig, numClusters)
		for i := range numClusters {
			tightCfgs[i] = hybridUintConfig{splitExponent: 3, split: 8, msbInToken: tightMSB, lsbInToken: 0}
		}
		configs = tightCfgs
		maxTok = maxTightTok
	}
	maxLZSym := uint32(256)
	if maxTok >= minSymbol {
		minSymbol = 256
		maxLZSym = 512
	}
	specialDistMap := buildLZ77SpecialDistMap(distMultiplier)
	headBuf := getLZ77HashBuf()
	defer putLZ77HashBuf(headBuf)
	head := &headBuf.head
	genHi := headBuf.nextGen()
	hash3 := func(a, b, c uint32) uint32 {
		h := a*2654435761 ^ b*2246822519 ^ c*3266489917
		return (h >> (32 - lz77HashBits)) & (lz77HashSize - 1)
	}
	distCluster := uint8(numClusters)
	totalClusters := numClusters + 1
	allClusters := make([]uint8, numDist+1)
	copy(allClusters, clusters)
	allClusters[numDist] = distCluster
	allConfigs := make([]hybridUintConfig, totalClusters)
	copy(allConfigs, configs)
	allConfigs[distCluster] = distConf
	symsBuf := getRawEncSymBuf(len(tokens))
	defer putRawEncSymBuf(symsBuf)
	syms := symsBuf.data
	n := len(tokens)
	matchedCount := 0
	for i := 0; i < n; {
		bestLen := 0
		bestDist := uint32(0)
		if i+int(minLength) <= n {
			h := hash3(tokens[i].val, tokens[i+1].val, tokens[i+2].val)
			entry := head[h]
			head[h] = genHi | uint64(uint32(i))
			prev := -1
			if entry&0xffffffff00000000 == genHi {
				prev = int(uint32(entry))
			}
			if prev >= 0 && i-prev <= lz77WinSize {
				maxL := min(n-i, 4096)
				l := 0
				for l < maxL && tokens[prev+l].val == tokens[i+l].val {
					l++
				}
				if l >= int(minLength) {
					bestLen = l
					bestDist = uint32(i - prev)
				}
			}
			if bestLen == 0 && i > 0 && tokens[i-1].val == tokens[i].val {
				maxL := min(n-i, 4096)
				l := 0
				for l < maxL && tokens[i-1+l].val == tokens[i+l].val {
					l++
				}
				if l >= int(minLength) {
					bestLen = l
					bestDist = 1
				}
			}
		}
		if bestLen >= int(minLength) {
			cl := allClusters[tokens[i].ctx]
			lTok, lNb, lEb := encodeHybridUintToken(lzLenConf, uint32(bestLen)-minLength)
			dCode := encodeLZ77DistCode(bestDist, distMultiplier, specialDistMap)
			dTok, dNb, dEb := encodeHybridUintToken(distConf, dCode)
			if minSymbol+uint32(lTok) < maxLZSym && uint32(dTok) < 256 {
				syms = append(syms, rawEncSym{cluster: cl, sym: uint16(minSymbol + uint32(lTok)), nb: lNb, eb: lEb})
				syms = append(syms, rawEncSym{cluster: distCluster, sym: uint16(dTok), nb: dNb, eb: dEb})
				matchedCount += bestLen
				end := min(i+bestLen, n-2)
				for k := i + 1; k < end; k++ {
					head[hash3(tokens[k].val, tokens[k+1].val, tokens[k+2].val)] = genHi | uint64(uint32(k))
				}
				i += bestLen
				continue
			}
		}
		cl := allClusters[tokens[i].ctx]
		tok, nb, eb := encodeHybridUintToken(allConfigs[cl], tokens[i].val)
		syms = append(syms, rawEncSym{cluster: cl, sym: uint16(tok), nb: nb, eb: eb})
		i++
	}
	symsBuf.data = syms
	if matchedCount*10 < n*2 {
		if preferANS {
			return encodeEntropyStreamANS(bw, numDist, tokens, clusters, origConfigs)
		}
		encodeEntropyStreamPrefix(bw, numDist, tokens, clusters, origConfigs)
		return nil
	}
	const logAlpha = 8
	const maxAlpha = 1 << logAlpha
	useANS := preferANS
	for i := range totalClusters {
		if allConfigs[i].splitExponent > logAlpha {
			useANS = false
			break
		}
	}
	maxSym := make([]int, totalClusters)
	for _, s := range syms {
		if int(s.sym)+1 > maxSym[s.cluster] {
			maxSym[s.cluster] = int(s.sym) + 1
		}
		if int(s.sym) >= maxAlpha {
			useANS = false
		}
	}
	freqs := make([][]uint64, totalClusters)
	for c := range totalClusters {
		sz := maxSym[c]
		if sz < 1 {
			sz = 1
		}
		if useANS && sz < maxAlpha {
			sz = maxAlpha
		}
		freqs[c] = make([]uint64, sz)
	}
	for _, s := range syms {
		freqs[s.cluster][s.sym]++
	}
	bw.writeBool(true)
	if err := bw.writeU32(minSymbol, 224, 0, 512, 0, 4096, 0, 8, 15); err != nil {
		return err
	}
	if err := bw.writeU32(minLength, 3, 0, 4, 0, 5, 2, 9, 8); err != nil {
		return err
	}
	writeHybridUintConfig(bw, lzLenConf, 8)
	writeContextMap(bw, allClusters, totalClusters)
	if !useANS {
		bw.writeBool(true)
		for i := range totalClusters {
			writeHybridUintConfig(bw, allConfigs[i], 15)
		}
		for c := range totalClusters {
			cnt := max(maxSym[c], 1)
			if cnt <= 1 {
				bw.writeBool(false)
			} else {
				bw.writeBool(true)
				nBits := uint32(bits.Len32(uint32(cnt-1)) - 1)
				bw.writeBits(uint64(nBits), 4)
				bw.writeBits(uint64(uint32(cnt-1)-(1<<nBits)), int(nBits))
			}
		}
		huffEnc := make([][]huffEncCode, totalClusters)
		for c := range totalClusters {
			cnt := max(maxSym[c], 1)
			lens := buildOptimalPrefixLengths(freqs[c][:cnt], 15)
			writePrefixCode(bw, lens, cnt)
			huffEnc[c] = buildCanonicalHuffEnc(lens)
		}
		ee := entropyEncoder{
			usePrefix: true,
			huffEnc:   huffEnc,
		}
		ee.encodeRawSyms(bw, syms)
		return nil
	}
	bw.writeBool(false)
	bw.writeBits(logAlpha-5, 2)
	for i := range totalClusters {
		writeHybridUintConfig(bw, allConfigs[i], logAlpha)
	}
	ansSyms, invAlias, invBuf, err := buildFlatANSEncoderTables(bw, freqs, totalClusters, logAlpha)
	if err != nil {
		return err
	}
	ee := entropyEncoder{
		ansLogAlp:   logAlpha,
		ansSyms:     ansSyms,
		invAlias:    invAlias,
		invAliasBuf: invBuf,
	}
	defer ee.release()
	ee.encodeRawSyms(bw, syms)
	return nil
}

// defaultHybridUintConfig 按最大令牌值选择不超29位尾数宽度的默认混合无符号整数配置
// 入参: maxVal 令牌流中的最大无符号值
// 返回: hybridUintConfig 合规的混合无符号整数配置
func defaultHybridUintConfig(maxVal uint32) hybridUintConfig {
	msb := uint32(1)
	if maxVal >= 1<<30 {
		msb = 2
	}
	return hybridUintConfig{splitExponent: 4, split: 16, msbInToken: msb, lsbInToken: 0}
}

// buildAndWriteEntropyEncoderWithLZ77 支持多条令牌流联合统计并按需启用LZ77共享码表的熵编码器构建函数
// 入参: bw 目标位写入器, numDist 上下文数量, clusters 上下文到聚类映射表, streams 参与联合统计的令牌流集合, streamMults 各流对应的LZ77二维行跨度乘数, configs 各聚类混合无符号整数配置, preferANS 是否优先使用rANS编码, useLZ77 是否尝试启用共享LZ77匹配
// 返回: *entropyEncoder 构建好的共享熵编码器, *rawEncSymStreams 启用LZ77时各流对应的池化原始符号容器（未启用为nil）, error 编码错误
func buildAndWriteEntropyEncoderWithLZ77(
	bw *bitWriter,
	numDist int,
	clusters []uint8,
	streams [][]entropyToken,
	streamMults []uint32,
	configs []hybridUintConfig,
	preferANS bool,
	useLZ77 bool,
) (*entropyEncoder, *rawEncSymStreams, error) {
	if numDist <= 0 {
		numDist = 1
	}
	if !useLZ77 || len(streams) == 0 {
		ee, err := buildAndWriteEntropyEncoder(bw, numDist, clusters, streams, configs, preferANS)
		return ee, nil, err
	}
	if len(clusters) != numDist {
		clusters = make([]uint8, numDist)
	}
	numClusters := 1
	for _, c := range clusters {
		if int(c)+1 > numClusters {
			numClusters = int(c) + 1
		}
	}
	if numClusters >= 255 {
		ee, err := buildAndWriteEntropyEncoder(bw, numDist, clusters, streams, configs, preferANS)
		return ee, nil, err
	}
	var maxTokenVal uint32
	totalTokens := 0
	for _, st := range streams {
		totalTokens += len(st)
		for _, t := range st {
			if t.val > maxTokenVal {
				maxTokenVal = t.val
			}
		}
	}
	if totalTokens < 64 {
		ee, err := buildAndWriteEntropyEncoder(bw, numDist, clusters, streams, configs, preferANS)
		return ee, nil, err
	}
	origConfigs := configs
	if len(configs) != numClusters {
		defCfg := defaultHybridUintConfig(maxTokenVal)
		configs = make([]hybridUintConfig, numClusters)
		for i := range configs {
			configs[i] = defCfg
		}
	}
	var maxTok uint32
	for _, st := range streams {
		for _, t := range st {
			cl := clusters[t.ctx]
			tok, _, _ := encodeHybridUintToken(configs[cl], t.val)
			if uint32(tok) > maxTok {
				maxTok = uint32(tok)
			}
		}
	}
	if maxTok >= 256 {
		ee, err := buildAndWriteEntropyEncoder(bw, numDist, clusters, streams, origConfigs, preferANS)
		return ee, nil, err
	}
	minSymbol := uint32(224)
	const minLength = uint32(3)
	lzLenConf := hybridUintConfig{splitExponent: 4, split: 16, msbInToken: 1, lsbInToken: 0}
	distConf := hybridUintConfig{splitExponent: 4, split: 16, msbInToken: 1, lsbInToken: 0}
	if maxTok >= minSymbol && preferANS {
		tightMSB := uint32(1)
		maxTightTok := uint32(65)
		if maxTokenVal >= 1<<30 {
			tightMSB = 2
			maxTightTok = 123
		}
		tightCfgs := make([]hybridUintConfig, numClusters)
		for i := range numClusters {
			tightCfgs[i] = hybridUintConfig{splitExponent: 3, split: 8, msbInToken: tightMSB, lsbInToken: 0}
		}
		configs = tightCfgs
		maxTok = maxTightTok
	}
	maxLZSym := uint32(256)
	if maxTok >= minSymbol {
		minSymbol = 256
		maxLZSym = 512
	}
	distCluster := uint8(numClusters)
	totalClusters := numClusters + 1
	allClusters := make([]uint8, numDist+1)
	copy(allClusters, clusters)
	allClusters[numDist] = distCluster
	allConfigs := make([]hybridUintConfig, totalClusters)
	copy(allConfigs, configs)
	allConfigs[distCluster] = distConf
	headBuf := getLZ77HashBuf()
	defer putLZ77HashBuf(headBuf)
	head := &headBuf.head
	hash3 := func(a, b, c uint32) uint32 {
		h := a*2654435761 ^ b*2246822519 ^ c*3266489917
		return (h >> (32 - lz77HashBits)) & (lz77HashSize - 1)
	}
	allSyms := make([][]rawEncSym, len(streams))
	symBufs := make([]*rawEncSymBuf, len(streams))
	releaseSymBufs := func() {
		for i, b := range symBufs {
			if b != nil {
				putRawEncSymBuf(b)
				symBufs[i] = nil
			}
		}
	}
	totalMatched := 0
	for sIdx, tokens := range streams {
		n := len(tokens)
		if n == 0 {
			continue
		}
		var mult uint32
		if sIdx < len(streamMults) {
			mult = streamMults[sIdx]
		}
		specialDistMap := buildLZ77SpecialDistMap(mult)
		genHi := headBuf.nextGen()
		sb := getRawEncSymBuf(n)
		syms := sb.data
		for i := 0; i < n; {
			bestLen := 0
			bestDist := uint32(0)
			if i+int(minLength) <= n {
				h := hash3(tokens[i].val, tokens[i+1].val, tokens[i+2].val)
				entry := head[h]
				head[h] = genHi | uint64(uint32(i))
				prev := -1
				if entry&0xffffffff00000000 == genHi {
					prev = int(uint32(entry))
				}
				if prev >= 0 && i-prev <= lz77WinSize {
					maxL := min(n-i, 4096)
					l := 0
					for l < maxL && tokens[prev+l].val == tokens[i+l].val {
						l++
					}
					if l >= int(minLength) {
						bestLen = l
						bestDist = uint32(i - prev)
					}
				}
				if bestLen == 0 && i > 0 && tokens[i-1].val == tokens[i].val {
					maxL := min(n-i, 4096)
					l := 0
					for l < maxL && tokens[i-1+l].val == tokens[i+l].val {
						l++
					}
					if l >= int(minLength) {
						bestLen = l
						bestDist = 1
					}
				}
			}
			if bestLen >= int(minLength) {
				cl := allClusters[tokens[i].ctx]
				lTok, lNb, lEb := encodeHybridUintToken(lzLenConf, uint32(bestLen)-minLength)
				dCode := encodeLZ77DistCode(bestDist, mult, specialDistMap)
				dTok, dNb, dEb := encodeHybridUintToken(distConf, dCode)
				if minSymbol+uint32(lTok) < maxLZSym && uint32(dTok) < 256 {
					syms = append(syms, rawEncSym{cluster: cl, sym: uint16(minSymbol + uint32(lTok)), nb: lNb, eb: lEb})
					syms = append(syms, rawEncSym{cluster: distCluster, sym: uint16(dTok), nb: dNb, eb: dEb})
					totalMatched += bestLen
					end := min(i+bestLen, n-2)
					for k := i + 1; k < end; k++ {
						head[hash3(tokens[k].val, tokens[k+1].val, tokens[k+2].val)] = genHi | uint64(uint32(k))
					}
					i += bestLen
					continue
				}
			}
			cl := allClusters[tokens[i].ctx]
			tok, nb, eb := encodeHybridUintToken(allConfigs[cl], tokens[i].val)
			syms = append(syms, rawEncSym{cluster: cl, sym: uint16(tok), nb: nb, eb: eb})
			i++
		}
		sb.data = syms
		symBufs[sIdx] = sb
		allSyms[sIdx] = syms
	}
	if totalMatched*10 < totalTokens*2 {
		releaseSymBufs()
		ee, err := buildAndWriteEntropyEncoder(bw, numDist, clusters, streams, origConfigs, preferANS)
		return ee, nil, err
	}
	const logAlpha = 8
	const maxAlpha = 1 << logAlpha
	useANS := preferANS
	for i := range totalClusters {
		if allConfigs[i].splitExponent > logAlpha {
			useANS = false
			break
		}
	}
	maxSym := make([]int, totalClusters)
	for _, syms := range allSyms {
		for _, s := range syms {
			if int(s.sym)+1 > maxSym[s.cluster] {
				maxSym[s.cluster] = int(s.sym) + 1
			}
			if int(s.sym) >= maxAlpha {
				useANS = false
			}
		}
	}
	freqs := make([][]uint64, totalClusters)
	for c := range totalClusters {
		sz := max(maxSym[c], 1)
		if useANS && sz < maxAlpha {
			sz = maxAlpha
		}
		freqs[c] = make([]uint64, sz)
	}
	for _, syms := range allSyms {
		for _, s := range syms {
			freqs[s.cluster][s.sym]++
		}
	}
	bw.writeBool(true)
	if err := bw.writeU32(minSymbol, 224, 0, 512, 0, 4096, 0, 8, 15); err != nil {
		releaseSymBufs()
		return nil, nil, err
	}
	if err := bw.writeU32(minLength, 3, 0, 4, 0, 5, 2, 9, 8); err != nil {
		releaseSymBufs()
		return nil, nil, err
	}
	writeHybridUintConfig(bw, lzLenConf, 8)
	writeContextMap(bw, allClusters, totalClusters)
	ee := &entropyEncoder{
		clusters:  allClusters,
		configs:   allConfigs,
		usePrefix: !useANS,
	}
	if !useANS {
		bw.writeBool(true)
		for i := range totalClusters {
			writeHybridUintConfig(bw, allConfigs[i], 15)
		}
		for c := range totalClusters {
			cnt := max(maxSym[c], 1)
			if cnt <= 1 {
				bw.writeBool(false)
			} else {
				bw.writeBool(true)
				nBits := uint32(bits.Len32(uint32(cnt-1)) - 1)
				bw.writeBits(uint64(nBits), 4)
				bw.writeBits(uint64(uint32(cnt-1)-(1<<nBits)), int(nBits))
			}
		}
		ee.huffEnc = make([][]huffEncCode, totalClusters)
		for c := range totalClusters {
			cnt := max(maxSym[c], 1)
			lens := buildOptimalPrefixLengths(freqs[c][:cnt], 15)
			writePrefixCode(bw, lens, cnt)
			ee.huffEnc[c] = buildCanonicalHuffEnc(lens)
		}
		return ee, &rawEncSymStreams{streams: allSyms, bufs: symBufs}, nil
	}
	bw.writeBool(false)
	bw.writeBits(logAlpha-5, 2)
	for i := range totalClusters {
		writeHybridUintConfig(bw, allConfigs[i], logAlpha)
	}
	ansSyms, invAlias, invBuf, err := buildFlatANSEncoderTables(bw, freqs, totalClusters, logAlpha)
	if err != nil {
		releaseSymBufs()
		return nil, nil, err
	}
	ee.ansLogAlp = logAlpha
	ee.ansSyms = ansSyms
	ee.invAlias = invAlias
	ee.invAliasBuf = invBuf
	return ee, &rawEncSymStreams{streams: allSyms, bufs: symBufs}, nil
}

// getNLog2Table 懒初始化并返回[0,4096)整数的n*log2(n)只读查表
// 返回: *[nLog2TabSize]float64 只读查表指针
func getNLog2Table() *[nLog2TabSize]float64 {
	nLog2TabOnce.Do(func() {
		t := new([nLog2TabSize]float64)
		for i := 1; i < nLog2TabSize; i++ {
			f := float64(i)
			t[i] = f * math.Log2(f)
		}
		nLog2Tab = t
	})
	return nLog2Tab
}

// clusterHistograms 基于预计算n*log2(n)查表与分布头开销增量对初始聚类执行贪心合并以压缩熵流体积
// 入参: clusters 初始上下文到聚类映射表, streams 参与联合统计的令牌流集合, cfg 混合无符号整数配置, maxClusters 目标最大聚类数
// 返回: []uint8 合并重编号后的上下文聚类映射表, int 合并后的活跃聚类总数
func clusterHistograms(clusters []uint8, streams [][]entropyToken, cfg hybridUintConfig, maxClusters int) ([]uint8, int) {
	if maxClusters < 1 {
		maxClusters = 1
	}
	if maxClusters > 255 {
		maxClusters = 255
	}
	var used [256]bool
	for _, st := range streams {
		for _, t := range st {
			if int(t.ctx) < len(clusters) {
				used[clusters[t.ctx]] = true
			}
		}
	}
	var initRemap [256]uint8
	k := 0
	for c := range 256 {
		if used[c] {
			initRemap[c] = uint8(k)
			k++
		}
	}
	if k <= 1 {
		return make([]uint8, len(clusters)), 1
	}
	const bins = 256
	flatHists := make([]uint64, k*bins)
	hists := make([][]uint64, k)
	totals := make([]uint64, k)
	for i := range k {
		hists[i] = flatHists[i*bins : (i+1)*bins]
	}
	for _, st := range streams {
		for _, t := range st {
			if int(t.ctx) >= len(clusters) {
				continue
			}
			c := initRemap[clusters[t.ctx]]
			tok, _, _ := encodeHybridUintToken(cfg, t.val)
			b := int(tok)
			if b >= bins {
				b = bins - 1
			}
			hists[c][b]++
			totals[c]++
		}
	}
	tab := getNLog2Table()
	nLog2 := func(n uint64) float64 {
		if n < nLog2TabSize {
			return tab[n]
		}
		f := float64(n)
		return f * math.Log2(f)
	}
	histCost := func(h []uint64, tot uint64) float64 {
		if tot == 0 {
			return 0
		}
		var entropy float64
		nonZero := 0
		lastSym := 0
		for i, f := range h {
			if f > 0 {
				nonZero++
				lastSym = i
				if f < nLog2TabSize {
					entropy -= tab[f]
				} else {
					ff := float64(f)
					entropy -= ff * math.Log2(ff)
				}
			}
		}
		entropy += nLog2(tot)
		var hdr float64
		switch {
		case nonZero <= 1:
			hdr = 10.0
		case nonZero == 2:
			hdr = 28.0
		default:
			hdr = 20.0 + 5.5*float64(lastSym+1) + 2.5*float64(nonZero)
		}
		return entropy + hdr
	}
	costs := make([]float64, k)
	maxBins := make([]int, k)
	active := make([]bool, k)
	parent := make([]int, k)
	for i := range k {
		mb := 0
		for b := bins - 1; b >= 0; b-- {
			if hists[i][b] > 0 {
				mb = b + 1
				break
			}
		}
		maxBins[i] = mb
		costs[i] = histCost(hists[i][:mb], totals[i])
		active[i] = true
		parent[i] = i
	}
	pairDelta := make([]float64, k*k)
	calcPair := func(i, j int) float64 {
		hi := hists[i]
		hj := hists[j]
		lim := max(maxBins[i], maxBins[j])
		tot := totals[i] + totals[j]
		if tot == 0 {
			return -costs[i] - costs[j]
		}
		var entropy float64
		nonZero := 0
		lastSym := 0
		for b := range lim {
			f := hi[b] + hj[b]
			if f > 0 {
				nonZero++
				lastSym = b
				if f < nLog2TabSize {
					entropy -= tab[f]
				} else {
					ff := float64(f)
					entropy -= ff * math.Log2(ff)
				}
			}
		}
		entropy += nLog2(tot)
		var hdr float64
		switch {
		case nonZero <= 1:
			hdr = 10.0
		case nonZero == 2:
			hdr = 28.0
		default:
			hdr = 20.0 + 5.5*float64(lastSym+1) + 2.5*float64(nonZero)
		}
		return entropy + hdr - costs[i] - costs[j]
	}
	for i := range k {
		for j := i + 1; j < k; j++ {
			pairDelta[i*k+j] = calcPair(i, j)
		}
	}
	activeCount := k
	for activeCount > 1 {
		bestI, bestJ := -1, -1
		bestDelta := math.MaxFloat64
		for i := range k {
			if !active[i] {
				continue
			}
			row := i * k
			for j := i + 1; j < k; j++ {
				if !active[j] {
					continue
				}
				if d := pairDelta[row+j]; d < bestDelta {
					bestDelta = d
					bestI = i
					bestJ = j
				}
			}
		}
		if bestI < 0 || (activeCount <= maxClusters && bestDelta >= 0) {
			break
		}
		lim := max(maxBins[bestI], maxBins[bestJ])
		for b := range lim {
			hists[bestI][b] += hists[bestJ][b]
		}
		maxBins[bestI] = lim
		totals[bestI] += totals[bestJ]
		costs[bestI] = histCost(hists[bestI][:lim], totals[bestI])
		active[bestJ] = false
		for m := range k {
			if parent[m] == bestJ {
				parent[m] = bestI
			}
		}
		for m := range k {
			if !active[m] || m == bestI {
				continue
			}
			if m < bestI {
				pairDelta[m*k+bestI] = calcPair(m, bestI)
			} else {
				pairDelta[bestI*k+m] = calcPair(bestI, m)
			}
		}
		activeCount--
	}
	finalID := make([]uint8, k)
	nextID := uint8(0)
	for i := range k {
		if active[i] {
			finalID[i] = nextID
			nextID++
		}
	}
	out := make([]uint8, len(clusters))
	for i, c := range clusters {
		if used[c] {
			out[i] = finalID[parent[initRemap[c]]]
		}
	}
	return out, int(nextID)
}

// flushANSStackReg 使用寄存器化64位缓存与32位批量写出将rANS终态与逆序位段栈高效刷入bitWriter
// 入参: bw 目标位写入器, state 最终32位rANS状态, stack 逆序编码收集的位段栈
func flushANSStackReg(bw *bitWriter, state uint32, stack []ansBitChunk) {
	needBytes := len(stack)*4 + 16
	pos := len(bw.data)
	if cap(bw.data)-pos < needBytes {
		newCap := max(cap(bw.data)*2, pos+needBytes)
		nd := make([]byte, pos+needBytes, newCap)
		copy(nd, bw.data)
		bw.data = nd
	} else {
		bw.data = bw.data[:pos+needBytes]
	}
	out := bw.data
	bBuf := bw.buf
	bBits := bw.bits
	for bBits >= 32 {
		binary.LittleEndian.PutUint32(out[pos:], uint32(bBuf))
		pos += 4
		bBuf >>= 32
		bBits -= 32
	}
	bBuf |= uint64(state) << uint(bBits)
	bBits += 32
	binary.LittleEndian.PutUint32(out[pos:], uint32(bBuf))
	pos += 4
	bBuf >>= 32
	bBits -= 32
	for i := len(stack) - 1; i >= 0; i-- {
		ch := stack[i]
		bBuf |= uint64(ch.val) << uint(bBits)
		bBits += int(ch.bits)
		if bBits >= 32 {
			binary.LittleEndian.PutUint32(out[pos:], uint32(bBuf))
			pos += 4
			bBuf >>= 32
			bBits -= 32
		}
	}
	for bBits >= 8 {
		out[pos] = byte(bBuf)
		pos++
		bBuf >>= 8
		bBits -= 8
	}
	bw.data = out[:pos]
	bw.buf = bBuf
	bw.bits = bBits
}

// nextGen 递增LZ77哈希表代际戳，仅在32位回绕归零时清空底层数组
// 返回: uint64 移位至高32位的当前代际标记
func (b *lz77HashBuf) nextGen() uint64 {
	b.gen++
	if b.gen == 0 {
		clear(b.head[:])
		b.gen = 1
	}
	return uint64(b.gen) << 32
}

// release 将熵编码器独占的池化扁平逆别名查找表归还对象池复用
func (ee *entropyEncoder) release() {
	if ee == nil || ee.invAliasBuf == nil {
		return
	}
	putANSInvAliasBuf(ee.invAliasBuf)
	ee.invAliasBuf = nil
	ee.invAlias = nil
}

// release 将多流LZ77持有的全部原始符号缓冲归还分桶对象池
func (s *rawEncSymStreams) release() {
	if s == nil {
		return
	}
	for i, b := range s.bufs {
		if b != nil {
			putRawEncSymBuf(b)
			s.bufs[i] = nil
		}
	}
	s.streams = nil
}

// decode 使用两级哈夫曼查找表从位读取器解码单个前缀码符号
// 入参: br 源位读取器
// 返回: uint16 解码得到的符号值
func (ht *huffTable) decode(br *bitReader) uint16 {
	v := uint32(br.peekBits(huffRootBits))
	e := ht.root[v]
	if e.bits != 0xff {
		br.consumeBits(int(e.bits))
		return e.sym
	}
	br.consumeBits(huffRootBits)
	sb := ht.subBits[v]
	sv := uint32(br.peekBits(int(sb)))
	se := ht.sub[ht.subOff[v]+sv]
	br.consumeBits(int(se.bits))
	return se.sym
}

// memoryBytes 估算熵解码器当前常驻内存字节数
// 返回: uint64 常驻内存估算字节数
func (ed *entropyDecoder) memoryBytes() uint64 {
	if ed == nil {
		return 0
	}
	total := uint64(len(ed.clusters)) + uint64(len(ed.ansTable))*4 + uint64(len(ed.ansSingle))*2 + uint64(len(ed.window))*4
	for i := range ed.huff {
		total += huffRootSize*4 + uint64(len(ed.huff[i].sub))*4 + uint64(len(ed.huff[i].subBits)) + uint64(len(ed.huff[i].subOff))*4
	}
	return total
}

// release 将当前熵解码器独占的扁平ANS查找表与LZ77窗口缓冲归还对象池复用
func (ed *entropyDecoder) release() {
	if ed == nil {
		return
	}
	ed.releaseWindow()
	if ed.ansBuf == nil {
		return
	}
	b := ed.ansBuf
	ed.ansBuf = nil
	ed.ansTable = nil
	capCl := cap(b.data) >> ansLogTabSize
	if capCl > 0 && capCl <= ansPoolMaxCl && (capCl&(capCl-1)) == 0 {
		idx := bits.Len(uint(capCl - 1))
		b.data = b.data[:capCl*ansTabSize]
		ansTablePools[idx].Put(b)
	}
}

// releaseWindow 将当前熵解码器持有的池化LZ77滑动窗口缓冲归还对象池复用
func (ed *entropyDecoder) releaseWindow() {
	if ed == nil || ed.winBuf == nil {
		return
	}
	putLZ77WinBuf(ed.winBuf)
	ed.winBuf = nil
	ed.window = nil
}

// cloneForStream 共享只读码表并克隆独立解码状态以供单个子流使用
// 入参: distMultiplier LZ77二维特殊距离行跨度乘数
// 返回: *entropyDecoder 带有独立状态与延迟分配滑动窗口的熵解码器副本
func (ed *entropyDecoder) cloneForStream(distMultiplier uint32) *entropyDecoder {
	return &entropyDecoder{
		numDist:         ed.numDist,
		numClusters:     ed.numClusters,
		lz77:            ed.lz77,
		lzDistCtx:       ed.lzDistCtx,
		lzLenConf:       ed.lzLenConf,
		clusters:        ed.clusters,
		configs:         ed.configs,
		usePrefix:       ed.usePrefix,
		logAlphabetSize: ed.logAlphabetSize,
		huff:            ed.huff,
		ansTable:        ed.ansTable,
		ansSingle:       ed.ansSingle,
		distMultiplier:  distMultiplier,
	}
}

// readSymbol 按指定聚类从位读取器解码单个哈夫曼或rANS原始符号
// 入参: br 源位读取器, cluster 目标分布聚类编号
// 返回: uint32 解码得到的符号值, error 读取或越界错误
func (ed *entropyDecoder) readSymbol(br *bitReader, cluster uint8) (uint32, error) {
	if ed.usePrefix {
		sym := uint32(ed.huff[cluster].decode(br))
		if err := br.checkOverrun(); err != nil {
			return 0, err
		}
		return sym, nil
	}
	if !ed.stateInited {
		s, err := br.readBits(32)
		if err != nil {
			return 0, err
		}
		if s < (1 << 16) {
			return 0, formatErr("entropy", "invalid initial ANS state")
		}
		ed.state = uint32(s)
		ed.stateInited = true
	}
	e := ed.ansTable[(uint32(cluster)<<ansLogTabSize)|(ed.state&ansTabMask)]
	sym := e & 0xff
	ed.state = ((e>>20)+1)*(ed.state>>ansLogTabSize) + ((e >> 8) & ansTabMask)
	if ed.state < (1 << 16) {
		v, err := br.readBits(16)
		if err != nil {
			return 0, err
		}
		ed.state = (ed.state << 16) | uint32(v)
	}
	return sym, nil
}

// readUint 按给定上下文解码下一个无符号整数并处理LZ77历史窗口回溯复制
// 入参: br 源位读取器, ctx 上下文索引
// 返回: uint32 解码得到的无符号整数, error 读取或上下文越界错误
func (ed *entropyDecoder) readUint(br *bitReader, ctx int) (uint32, error) {
	if ed.numToCopy > 0 {
		ed.lz77Ensure()
		var r uint32
		if ed.copyPos < ed.numDecoded {
			r = ed.window[ed.copyPos&lz77WinMask]
		}
		ed.copyPos++
		ed.numToCopy--
		ed.window[ed.numDecoded&lz77WinMask] = r
		ed.numDecoded++
		return r, nil
	}
	if ctx < 0 || ctx >= len(ed.clusters) {
		return 0, formatErr("entropy", "context index out of range")
	}
	cluster := ed.clusters[ctx]
	token, err := ed.readSymbol(br, cluster)
	if err != nil {
		return 0, err
	}
	if ed.lz77.enabled && token >= ed.lz77.minSymbol {
		nCopy, err := readHybridUintValue(br, ed.lzLenConf, token-ed.lz77.minSymbol)
		if err != nil {
			return 0, err
		}
		if uint64(nCopy)+uint64(ed.lz77.minLength) > math.MaxUint32 {
			return 0, formatErr("entropy", "LZ77 copy length overflow")
		}
		ed.numToCopy = nCopy + ed.lz77.minLength
		distCluster := ed.clusters[ed.lzDistCtx]
		distTok, err := ed.readSymbol(br, distCluster)
		if err != nil {
			return 0, err
		}
		dist, err := readHybridUintValue(br, ed.configs[distCluster], distTok)
		if err != nil {
			return 0, err
		}
		var d64 int64
		if ed.distMultiplier == 0 {
			d64 = int64(dist) + 1
		} else if dist < 120 {
			sd := kSpecialDistances[dist]
			d64 = int64(sd[0]) + int64(ed.distMultiplier)*int64(sd[1])
			if d64 < 1 {
				d64 = 1
			}
		} else {
			d64 = int64(dist) - 119
		}
		ed.lz77Ensure()
		if ed.numDecoded == 0 {
			ed.window[0] = 0
			ed.copyPos = 0
			ed.numDecoded = 1
			ed.numToCopy--
			return 0, nil
		}
		maxDist := int64(min(ed.numDecoded, uint64(lz77WinSize)))
		if d64 > maxDist {
			d64 = maxDist
		}
		ed.copyPos = ed.numDecoded - uint64(d64)
		r := ed.window[ed.copyPos&lz77WinMask]
		ed.copyPos++
		ed.numToCopy--
		ed.window[ed.numDecoded&lz77WinMask] = r
		ed.numDecoded++
		return r, nil
	}
	r, err := readHybridUintValue(br, ed.configs[cluster], token)
	if err != nil {
		return 0, err
	}
	if ed.lz77.enabled {
		ed.lz77Ensure()
		ed.window[ed.numDecoded&lz77WinMask] = r
		ed.numDecoded++
	}
	return r, nil
}

// ensureLZ77Capacity 按需从分桶池一次性分配或扩展LZ77滑动窗口至不小于need的2的幂容量（上限1M符号）
// 入参: need 预期历史窗口容量需求
func (ed *entropyDecoder) ensureLZ77Capacity(need int) {
	if need < 1<<lz77PoolMinBits {
		need = 1 << lz77PoolMinBits
	}
	if need > lz77WinSize {
		need = lz77WinSize
	}
	target := 1 << bits.Len(uint(need-1))
	if len(ed.window) >= target {
		return
	}
	nb := getLZ77WinBuf(target)
	if ed.numDecoded > 0 && len(ed.window) > 0 {
		valid := int(min(ed.numDecoded, uint64(len(ed.window))))
		copy(nb.data[:valid], ed.window[:valid])
	}
	if ed.winBuf != nil {
		putLZ77WinBuf(ed.winBuf)
	}
	ed.winBuf = nb
	ed.window = nb.data
}

// lz77Ensure 按需惰性分配并翻倍扩展LZ77历史滑动窗口直至规范上限1M符号
func (ed *entropyDecoder) lz77Ensure() {
	if ed.window == nil {
		ed.ensureLZ77Capacity(1 << lz77PoolMinBits)
		return
	}
	if ed.numDecoded < uint64(len(ed.window)) || len(ed.window) >= lz77WinSize {
		return
	}
	ed.ensureLZ77Capacity(len(ed.window) << 1)
}

// finish 在必要时初始化0符号rANS流的32位状态并校验终态签名
// 入参: br 源位读取器
// 返回: error 读取或终态校验错误
func (ed *entropyDecoder) finish(br *bitReader) error {
	if !ed.usePrefix && !ed.stateInited {
		s, err := br.readBits(32)
		if err != nil {
			return err
		}
		if s < (1 << 16) {
			return formatErr("entropy", "invalid initial ANS state")
		}
		ed.state = uint32(s)
		ed.stateInited = true
	}
	return ed.checkFinalState()
}

// checkFinalState 校验熵解码结束时rANS状态等于标准终态签名
// 返回: error 终态不匹配错误
func (ed *entropyDecoder) checkFinalState() error {
	if ed.usePrefix || !ed.stateInited {
		return nil
	}
	if ed.state != ansSignature {
		return formatErrf("entropy", "invalid ANS final state 0x%x", ed.state)
	}
	return nil
}

// singleSymbol 检查指定上下文是否采用无LZ77的单符号退化分布并返回该唯一符号
// 入参: ctx 上下文索引
// 返回: uint32 唯一符号值, bool 是否为单符号分布
func (ed *entropyDecoder) singleSymbol(ctx int) (uint32, bool) {
	if ed.lz77.enabled || ctx < 0 || ctx >= len(ed.clusters) {
		return 0, false
	}
	cl := int(ed.clusters[ctx])
	if ed.usePrefix {
		if cl < len(ed.huff) && ed.huff[cl].root[0].bits == 0 {
			return uint32(ed.huff[cl].root[0].sym), true
		}
		return 0, false
	}
	if cl < len(ed.ansSingle) && ed.ansSingle[cl] >= 0 {
		return uint32(ed.ansSingle[cl]), true
	}
	return 0, false
}

// init 将熵解码器与位读取器的热状态加载至栈上寄存器化读取器，若需初始化rANS状态则立即读取32位初值
// 入参: ed 目标熵解码器, br 源位读取器
// 返回: error 初始rANS状态读取或校验错误
func (fr *entropyFastReader) init(ed *entropyDecoder, br *bitReader) error {
	return fr.initWithHint(ed, br, 0)
}

// initWithHint 按预期符号数上界一次性预配LZ77滑动窗口并加载全部热状态至栈上寄存器化读取器
// 入参: ed 目标熵解码器, br 源位读取器, expectedSyms 本次热循环预期最大解码符号数（<=0时按完整窗口分配）
// 返回: error 初始rANS状态读取或校验错误
func (fr *entropyFastReader) initWithHint(ed *entropyDecoder, br *bitReader, expectedSyms int) error {
	if !ed.usePrefix && !ed.stateInited {
		s, err := br.readBits(32)
		if err != nil {
			return err
		}
		if s < (1 << 16) {
			return formatErr("entropy", "invalid initial ANS state")
		}
		ed.state = uint32(s)
		ed.stateInited = true
	}
	fr.ed = ed
	fr.br = br
	fr.data = br.data
	fr.dataLen = len(br.data)
	fr.bytePos = br.bytePos
	fr.overrun = br.overrun
	fr.buf = br.buf
	fr.bits = br.bits
	fr.state = ed.state
	fr.clusters = ed.clusters
	fr.configs = ed.configs
	fr.ansTable = ed.ansTable
	fr.huff = ed.huff
	if ed.lz77.enabled {
		need := lz77WinSize
		if expectedSyms > 0 {
			n64 := ed.numDecoded + uint64(expectedSyms)
			if n64 < uint64(lz77WinSize) {
				need = int(n64)
			}
		}
		ed.ensureLZ77Capacity(need)
		fr.lzWindow = ed.window
		fr.lzWinMask = uint64(len(ed.window) - 1)
		fr.lzNumToCopy = ed.numToCopy
		fr.lzMinSymbol = ed.lz77.minSymbol
		fr.lzCopyPos = ed.copyPos
		fr.lzNumDecoded = ed.numDecoded
	}
	return nil
}

// sync 将寄存器化位流、rANS与LZ77状态同步写回底层bitReader与entropyDecoder
func (fr *entropyFastReader) sync() {
	fr.br.bytePos = fr.bytePos
	fr.br.overrun = fr.overrun
	fr.br.buf = fr.buf
	fr.br.bits = fr.bits
	fr.ed.state = fr.state
	if fr.ed.lz77.enabled {
		fr.ed.numToCopy = fr.lzNumToCopy
		fr.ed.copyPos = fr.lzCopyPos
		fr.ed.numDecoded = fr.lzNumDecoded
	}
}

// refill 向寄存器化位缓存补充至少57位有效比特或读取至码流末尾
func (fr *entropyFastReader) refill() {
	pos := fr.bytePos*8 - fr.bits
	byteIdx := pos >> 3
	if fr.overrun == 0 && byteIdx+8 <= fr.dataLen {
		shift := uint(pos & 7)
		fr.buf = binary.LittleEndian.Uint64(fr.data[byteIdx:]) >> shift
		fr.bytePos = byteIdx + 8
		fr.bits = 64 - int(shift)
		return
	}
	fr.refillSlow()
}

// refillSlow 在码流末尾或已越界时按字节填充寄存器化位缓存
func (fr *entropyFastReader) refillSlow() {
	for fr.bits <= 56 && fr.bytePos < fr.dataLen {
		fr.buf |= uint64(fr.data[fr.bytePos]) << fr.bits
		fr.bytePos++
		fr.bits += 8
	}
}

// failEOF 记录越界比特数并同步状态返回输入耗尽错误
// 入参: need 本次读取所需比特数
// 返回: error 输入不足错误
func (fr *entropyFastReader) failEOF(need int) error {
	fr.overrun += need - fr.bits
	fr.buf = 0
	fr.bits = 0
	fr.sync()
	return formatErr("bitstream", "unexpected end of bitstream")
}

// readPrefixSlow 处理超过哈夫曼根表位宽的二级子表查表解码
// 入参: ht 目标哈夫曼查找表指针, v 根表索引低位
// 返回: uint32 解码得到的原始符号令牌, error 越界读取错误
func (fr *entropyFastReader) readPrefixSlow(ht *huffTable, v uint32) (uint32, error) {
	if fr.bits < huffRootBits {
		return 0, fr.failEOF(huffRootBits)
	}
	fr.buf >>= huffRootBits
	fr.bits -= huffRootBits
	sb := ht.subBits[v]
	sv := uint32(fr.buf) & ((uint32(1) << sb) - 1)
	se := ht.sub[ht.subOff[v]+sv]
	b := int(se.bits)
	if fr.bits < b {
		return 0, fr.failEOF(b)
	}
	fr.buf >>= uint(b)
	fr.bits -= b
	return uint32(se.sym), nil
}

// readBitsFast 从寄存器化位缓存读取不超过32位的无符号整数并在越界时同步overrun返回错误
// 入参: n 读取比特数（0至31）
// 返回: uint64 读取结果, error 输入不足错误
func (fr *entropyFastReader) readBitsFast(n int) (uint64, error) {
	if fr.bits < n {
		fr.refill()
		if fr.bits < n {
			return 0, fr.failEOF(n)
		}
	}
	v := fr.buf & ((uint64(1) << uint(n)) - 1)
	fr.buf >>= uint(n)
	fr.bits -= n
	return v, nil
}

// readHybridFast 基于寄存器化位缓存解码混合无符号整数
// 入参: cfg 混合无符号整数配置, token 原始符号令牌
// 返回: uint32 解码结果, error 位宽或溢出错误
func (fr *entropyFastReader) readHybridFast(cfg hybridUintConfig, token uint32) (uint32, error) {
	if token < cfg.split {
		return token, nil
	}
	n := cfg.splitExponent - cfg.msbInToken - cfg.lsbInToken + ((token - cfg.split) >> (cfg.msbInToken + cfg.lsbInToken))
	if n >= 32 {
		fr.sync()
		return 0, formatErr("entropy", "hybrid uint bit width >= 32")
	}
	low := token & ((1 << cfg.lsbInToken) - 1)
	t := (token >> cfg.lsbInToken) & ((1 << cfg.msbInToken) - 1)
	t |= 1 << cfg.msbInToken
	extra, err := fr.readBitsFast(int(n))
	if err != nil {
		return 0, err
	}
	res := ((uint64(t)<<n | extra) << cfg.lsbInToken) | uint64(low)
	if res >= (uint64(1) << 32) {
		fr.sync()
		return 0, formatErr("entropy", "hybrid uint overflow 32-bit")
	}
	return uint32(res), nil
}

// readUintANSNoLZ 在无LZ77的rANS模式下以单次扁平查表和寄存器化位流解码下一个无符号整数
// 入参: ctx 上下文索引
// 返回: uint32 解码结果, error 读取或越界错误
func (fr *entropyFastReader) readUintANSNoLZ(ctx int) (uint32, error) {
	cluster := fr.clusters[ctx]
	e := fr.ansTable[(uint32(cluster)<<ansLogTabSize)|(fr.state&ansTabMask)]
	tok := e & 0xff
	fr.state = ((e>>20)+1)*(fr.state>>ansLogTabSize) + ((e >> 8) & ansTabMask)
	if fr.state < (1 << 16) {
		if fr.bits < 16 {
			fr.refill()
			if fr.bits < 16 {
				return 0, fr.failEOF(16)
			}
		}
		fr.state = (fr.state << 16) | uint32(fr.buf&0xffff)
		fr.buf >>= 16
		fr.bits -= 16
	}
	cfg := fr.configs[cluster]
	if tok < cfg.split {
		return tok, nil
	}
	return fr.readHybridFast(cfg, tok)
}

// readUintPrefixNoLZ 在无LZ77的哈夫曼前缀码模式下以寄存器化位流解码下一个无符号整数
// 入参: ctx 上下文索引
// 返回: uint32 解码结果, error 读取或越界错误
func (fr *entropyFastReader) readUintPrefixNoLZ(ctx int) (uint32, error) {
	cluster := fr.clusters[ctx]
	ht := &fr.huff[cluster]
	if fr.bits < 15 {
		fr.refill()
	}
	v := uint32(fr.buf) & huffRootMask
	e := ht.root[v]
	var tok uint32
	if e.bits != 0xff {
		b := int(e.bits)
		if fr.bits < b {
			return 0, fr.failEOF(b)
		}
		fr.buf >>= uint(b)
		fr.bits -= b
		tok = uint32(e.sym)
	} else {
		var err error
		tok, err = fr.readPrefixSlow(ht, v)
		if err != nil {
			return 0, err
		}
	}
	cfg := fr.configs[cluster]
	if tok < cfg.split {
		return tok, nil
	}
	return fr.readHybridFast(cfg, tok)
}

// startLZ77Copy 解析LZ77匹配长度与二维特殊距离并输出回溯复制的首个符号
// 入参: tok 触发LZ77复制的原始令牌, usePrefix 是否使用前缀码模式
// 返回: uint32 回溯复制的首个无符号整数, error 读取或溢出错误
func (fr *entropyFastReader) startLZ77Copy(tok uint32, usePrefix bool) (uint32, error) {
	ed := fr.ed
	nCopy, err := fr.readHybridFast(ed.lzLenConf, tok-fr.lzMinSymbol)
	if err != nil {
		return 0, err
	}
	if uint64(nCopy)+uint64(ed.lz77.minLength) > math.MaxUint32 {
		fr.sync()
		return 0, formatErr("entropy", "LZ77 copy length overflow")
	}
	fr.lzNumToCopy = nCopy + ed.lz77.minLength
	distCluster := fr.clusters[ed.lzDistCtx]
	var distTok uint32
	if usePrefix {
		ht := &fr.huff[distCluster]
		if fr.bits < 15 {
			fr.refill()
		}
		v := uint32(fr.buf) & huffRootMask
		e := ht.root[v]
		if e.bits != 0xff {
			b := int(e.bits)
			if fr.bits < b {
				return 0, fr.failEOF(b)
			}
			fr.buf >>= uint(b)
			fr.bits -= b
			distTok = uint32(e.sym)
		} else {
			distTok, err = fr.readPrefixSlow(ht, v)
			if err != nil {
				return 0, err
			}
		}
	} else {
		e := fr.ansTable[(uint32(distCluster)<<ansLogTabSize)|(fr.state&ansTabMask)]
		distTok = e & 0xff
		fr.state = ((e>>20)+1)*(fr.state>>ansLogTabSize) + ((e >> 8) & ansTabMask)
		if fr.state < (1 << 16) {
			if fr.bits < 16 {
				fr.refill()
				if fr.bits < 16 {
					return 0, fr.failEOF(16)
				}
			}
			fr.state = (fr.state << 16) | uint32(fr.buf&0xffff)
			fr.buf >>= 16
			fr.bits -= 16
		}
	}
	dist, err := fr.readHybridFast(fr.configs[distCluster], distTok)
	if err != nil {
		return 0, err
	}
	var d64 int64
	if ed.distMultiplier == 0 {
		d64 = int64(dist) + 1
	} else if dist < 120 {
		sd := kSpecialDistances[dist]
		d64 = int64(sd[0]) + int64(ed.distMultiplier)*int64(sd[1])
		if d64 < 1 {
			d64 = 1
		}
	} else {
		d64 = int64(dist) - 119
	}
	if fr.lzNumDecoded == 0 {
		fr.lzWindow[0] = 0
		fr.lzCopyPos = 0
		fr.lzNumDecoded = 1
		fr.lzNumToCopy--
		return 0, nil
	}
	maxDist := int64(min(fr.lzNumDecoded, uint64(len(fr.lzWindow))))
	if d64 > maxDist {
		d64 = maxDist
	}
	fr.lzCopyPos = fr.lzNumDecoded - uint64(d64)
	win := fr.lzWindow
	mask := fr.lzWinMask
	r := win[fr.lzCopyPos&mask]
	fr.lzCopyPos++
	fr.lzNumToCopy--
	win[fr.lzNumDecoded&mask] = r
	fr.lzNumDecoded++
	return r, nil
}

// writeLZ77WindowSlice 将src切片批量环形写入LZ77滑动窗口并推进已解码游标
// 入参: src 待写入滑动窗口的无符号整数切片
func (fr *entropyFastReader) writeLZ77WindowSlice(src []uint32) {
	win := fr.lzWindow
	winLen := len(win)
	mask := fr.lzWinMask
	dstPos := fr.lzNumDecoded
	rem := len(src)
	off := 0
	for rem > 0 {
		di := int(dstPos & mask)
		step := min(rem, winLen-di)
		copy(win[di:di+step], src[off:off+step])
		dstPos += uint64(step)
		off += step
		rem -= step
	}
}

// copyLZ77Batch 从当前LZ77待复制队列批量拷贝符号至dst并同步环形写入窗口
// 入参: dst 目标符号缓冲切片
// 返回: int 实际批量拷贝的符号数量
func (fr *entropyFastReader) copyLZ77Batch(dst []uint32) int {
	cnt := min(len(dst), int(fr.lzNumToCopy))
	if cnt <= 0 {
		return 0
	}
	win := fr.lzWindow
	winLen := len(win)
	mask := fr.lzWinMask
	if fr.lzCopyPos >= fr.lzNumDecoded {
		clear(dst[:cnt])
		dstPos := fr.lzNumDecoded
		for rem := cnt; rem > 0; {
			di := int(dstPos & mask)
			step := min(rem, winLen-di)
			clear(win[di : di+step])
			dstPos += uint64(step)
			rem -= step
		}
		fr.lzCopyPos += uint64(cnt)
		fr.lzNumDecoded += uint64(cnt)
		fr.lzNumToCopy -= uint32(cnt)
		return cnt
	}
	dist := fr.lzNumDecoded - fr.lzCopyPos
	if dist == 1 {
		v := win[fr.lzCopyPos&mask]
		out := dst[:cnt]
		for i := range out {
			out[i] = v
		}
		dstPos := fr.lzNumDecoded
		rem := cnt
		for rem > 0 {
			di := int(dstPos & mask)
			step := min(rem, winLen-di)
			seg := win[di : di+step]
			for i := range seg {
				seg[i] = v
			}
			dstPos += uint64(step)
			rem -= step
		}
		fr.lzCopyPos += uint64(cnt)
		fr.lzNumDecoded += uint64(cnt)
		fr.lzNumToCopy -= uint32(cnt)
		return cnt
	}
	if dist >= uint64(cnt) {
		srcPos := fr.lzCopyPos
		dstPos := fr.lzNumDecoded
		rem := cnt
		off := 0
		for rem > 0 {
			si := int(srcPos & mask)
			di := int(dstPos & mask)
			step := min(rem, min(winLen-si, winLen-di))
			copy(dst[off:off+step], win[si:si+step])
			copy(win[di:di+step], dst[off:off+step])
			srcPos += uint64(step)
			dstPos += uint64(step)
			off += step
			rem -= step
		}
		fr.lzCopyPos = srcPos
		fr.lzNumDecoded = dstPos
		fr.lzNumToCopy -= uint32(cnt)
		return cnt
	}
	period := int(dist)
	srcPos := fr.lzCopyPos
	off := 0
	for rem := period; rem > 0; {
		si := int(srcPos & mask)
		step := min(rem, winLen-si)
		copy(dst[off:off+step], win[si:si+step])
		srcPos += uint64(step)
		off += step
		rem -= step
	}
	for filled := period; filled < cnt; {
		step := min(filled, cnt-filled)
		copy(dst[filled:filled+step], dst[:step])
		filled += step
	}
	fr.writeLZ77WindowSlice(dst[:cnt])
	fr.lzCopyPos += uint64(cnt)
	fr.lzNumDecoded += uint64(cnt)
	fr.lzNumToCopy -= uint32(cnt)
	return cnt
}

// skipLZ77Zeros 批量跳过当前LZ77待复制队列开头的连续零符号并同步清零滑动窗口对应段
// 入参: maxCnt 允许跳过的最大连续零数量
// 返回: int 实际跳过的连续零符号数量
func (fr *entropyFastReader) skipLZ77Zeros(maxCnt int) int {
	cnt := min(maxCnt, int(fr.lzNumToCopy))
	if cnt <= 0 {
		return 0
	}
	win := fr.lzWindow
	winLen := len(win)
	mask := fr.lzWinMask
	if fr.lzCopyPos >= fr.lzNumDecoded {
		dstPos := fr.lzNumDecoded
		for rem := cnt; rem > 0; {
			di := int(dstPos & mask)
			step := min(rem, winLen-di)
			clear(win[di : di+step])
			dstPos += uint64(step)
			rem -= step
		}
		fr.lzCopyPos += uint64(cnt)
		fr.lzNumDecoded += uint64(cnt)
		fr.lzNumToCopy -= uint32(cnt)
		return cnt
	}
	dist := fr.lzNumDecoded - fr.lzCopyPos
	if dist == 1 {
		if win[fr.lzCopyPos&mask] != 0 {
			return 0
		}
		dstPos := fr.lzNumDecoded
		for rem := cnt; rem > 0; {
			di := int(dstPos & mask)
			step := min(rem, winLen-di)
			clear(win[di : di+step])
			dstPos += uint64(step)
			rem -= step
		}
		fr.lzCopyPos += uint64(cnt)
		fr.lzNumDecoded += uint64(cnt)
		fr.lzNumToCopy -= uint32(cnt)
		return cnt
	}
	scanLim := int(min(uint64(cnt), dist))
	zeros := 0
	srcPos := fr.lzCopyPos
	for zeros < scanLim {
		si := int(srcPos & mask)
		step := min(scanLim-zeros, winLen-si)
		seg := win[si : si+step]
		hit := -1
		for i, v := range seg {
			if v != 0 {
				hit = i
				break
			}
		}
		if hit >= 0 {
			zeros += hit
			break
		}
		zeros += step
		srcPos += uint64(step)
	}
	if zeros == 0 {
		return 0
	}
	if uint64(zeros) == dist {
		zeros = cnt
	}
	dstPos := fr.lzNumDecoded
	for rem := zeros; rem > 0; {
		di := int(dstPos & mask)
		step := min(rem, winLen-di)
		clear(win[di : di+step])
		dstPos += uint64(step)
		rem -= step
	}
	fr.lzCopyPos += uint64(zeros)
	fr.lzNumDecoded += uint64(zeros)
	fr.lzNumToCopy -= uint32(zeros)
	return zeros
}

// readUintANSLZ 在启用LZ77的rANS模式下以寄存器化状态免长度检查解码下一个无符号整数
// 入参: ctx 上下文索引
// 返回: uint32 解码结果, error 读取或越界错误
func (fr *entropyFastReader) readUintANSLZ(ctx int) (uint32, error) {
	if fr.lzNumToCopy > 0 {
		win := fr.lzWindow
		mask := fr.lzWinMask
		var r uint32
		if fr.lzCopyPos < fr.lzNumDecoded {
			r = win[fr.lzCopyPos&mask]
		}
		fr.lzCopyPos++
		fr.lzNumToCopy--
		win[fr.lzNumDecoded&mask] = r
		fr.lzNumDecoded++
		return r, nil
	}
	cluster := fr.clusters[ctx]
	e := fr.ansTable[(uint32(cluster)<<ansLogTabSize)|(fr.state&ansTabMask)]
	tok := e & 0xff
	fr.state = ((e>>20)+1)*(fr.state>>ansLogTabSize) + ((e >> 8) & ansTabMask)
	if fr.state < (1 << 16) {
		if fr.bits < 16 {
			fr.refill()
			if fr.bits < 16 {
				return 0, fr.failEOF(16)
			}
		}
		fr.state = (fr.state << 16) | uint32(fr.buf&0xffff)
		fr.buf >>= 16
		fr.bits -= 16
	}
	if tok >= fr.lzMinSymbol {
		return fr.startLZ77Copy(tok, false)
	}
	cfg := fr.configs[cluster]
	var r uint32
	if tok < cfg.split {
		r = tok
	} else {
		var err error
		r, err = fr.readHybridFast(cfg, tok)
		if err != nil {
			return 0, err
		}
	}
	fr.lzWindow[fr.lzNumDecoded&fr.lzWinMask] = r
	fr.lzNumDecoded++
	return r, nil
}

// readUintPrefixLZ 在启用LZ77的哈夫曼前缀码模式下以寄存器化状态免长度检查解码下一个无符号整数
// 入参: ctx 上下文索引
// 返回: uint32 解码结果, error 读取或越界错误
func (fr *entropyFastReader) readUintPrefixLZ(ctx int) (uint32, error) {
	if fr.lzNumToCopy > 0 {
		win := fr.lzWindow
		mask := fr.lzWinMask
		var r uint32
		if fr.lzCopyPos < fr.lzNumDecoded {
			r = win[fr.lzCopyPos&mask]
		}
		fr.lzCopyPos++
		fr.lzNumToCopy--
		win[fr.lzNumDecoded&mask] = r
		fr.lzNumDecoded++
		return r, nil
	}
	cluster := fr.clusters[ctx]
	ht := &fr.huff[cluster]
	if fr.bits < 15 {
		fr.refill()
	}
	v := uint32(fr.buf) & huffRootMask
	e := ht.root[v]
	var tok uint32
	if e.bits != 0xff {
		b := int(e.bits)
		if fr.bits < b {
			return 0, fr.failEOF(b)
		}
		fr.buf >>= uint(b)
		fr.bits -= b
		tok = uint32(e.sym)
	} else {
		var err error
		tok, err = fr.readPrefixSlow(ht, v)
		if err != nil {
			return 0, err
		}
	}
	if tok >= fr.lzMinSymbol {
		return fr.startLZ77Copy(tok, true)
	}
	cfg := fr.configs[cluster]
	var r uint32
	if tok < cfg.split {
		r = tok
	} else {
		var err error
		r, err = fr.readHybridFast(cfg, tok)
		if err != nil {
			return 0, err
		}
	}
	fr.lzWindow[fr.lzNumDecoded&fr.lzWinMask] = r
	fr.lzNumDecoded++
	return r, nil
}

// encodeStream 使用已构建的哈夫曼或rANS码表与寄存器化位缓冲将单条令牌流编码写入位写入器
// 入参: bw 目标位写入器, tokens 待编码令牌序列
func (ee *entropyEncoder) encodeStream(bw *bitWriter, tokens []entropyToken) {
	if ee.usePrefix {
		needBytes := len(tokens)*6 + 16
		pos := len(bw.data)
		if cap(bw.data)-pos < needBytes {
			newCap := max(cap(bw.data)*2, pos+needBytes)
			nd := make([]byte, pos+needBytes, newCap)
			copy(nd, bw.data)
			bw.data = nd
		} else {
			bw.data = bw.data[:pos+needBytes]
		}
		out := bw.data
		bBuf := bw.buf
		bBits := bw.bits
		clusters := ee.clusters
		configs := ee.configs
		huffEnc := ee.huffEnc
		for _, t := range tokens {
			cl := clusters[t.ctx]
			tok, nb, eb := encodeHybridUintToken(configs[cl], t.val)
			hc := huffEnc[cl][tok]
			if hc.bits > 0 {
				bBuf |= uint64(hc.code) << uint(bBits)
				bBits += int(hc.bits)
				if bBits >= 32 {
					binary.LittleEndian.PutUint32(out[pos:], uint32(bBuf))
					pos += 4
					bBuf >>= 32
					bBits -= 32
				}
			}
			if nb > 0 {
				bBuf |= uint64(eb) << uint(bBits)
				bBits += int(nb)
				if bBits >= 32 {
					binary.LittleEndian.PutUint32(out[pos:], uint32(bBuf))
					pos += 4
					bBuf >>= 32
					bBits -= 32
				}
			}
		}
		for bBits >= 8 {
			out[pos] = byte(bBuf)
			pos++
			bBuf >>= 8
			bBits -= 8
		}
		bw.data = out[:pos]
		bw.buf = bBuf
		bw.bits = bBits
		return
	}
	cbuf := getANSBitChunkBuf(len(tokens) * 2)
	defer putANSBitChunkBuf(cbuf)
	stack := cbuf.data
	state := uint32(ansSignature)
	syms := ee.ansSyms
	invAlias := ee.invAlias
	logAlp := ee.ansLogAlp
	clusters := ee.clusters
	configs := ee.configs
	for i := len(tokens) - 1; i >= 0; i-- {
		t := tokens[i]
		cl := clusters[t.ctx]
		tok, nb, eb := encodeHybridUintToken(configs[cl], t.val)
		if nb > 0 {
			stack = append(stack, ansBitChunk{val: eb, bits: nb})
		}
		es := syms[int(cl)<<logAlp+int(tok)]
		freq := es.freq
		if uint64(state) >= (uint64(freq) << 20) {
			stack = append(stack, ansBitChunk{val: state & 0xffff, bits: 16})
			state >>= 16
		}
		q, r := ansDivMod(state, freq, es.rcp)
		state = (q << ansLogTabSize) | uint32(invAlias[es.invOff+r])
	}
	cbuf.data = stack
	flushANSStackReg(bw, state, stack)
}

// encodeRawSyms 使用共享哈夫曼或rANS码表与寄存器化位缓冲将预先LZ77匹配转换的原始符号序列编码写入位写入器
// 入参: bw 目标位写入器, syms 预先转换的原始符号序列
func (ee *entropyEncoder) encodeRawSyms(bw *bitWriter, syms []rawEncSym) {
	if ee.usePrefix {
		needBytes := len(syms)*6 + 16
		pos := len(bw.data)
		if cap(bw.data)-pos < needBytes {
			newCap := max(cap(bw.data)*2, pos+needBytes)
			nd := make([]byte, pos+needBytes, newCap)
			copy(nd, bw.data)
			bw.data = nd
		} else {
			bw.data = bw.data[:pos+needBytes]
		}
		out := bw.data
		bBuf := bw.buf
		bBits := bw.bits
		huffEnc := ee.huffEnc
		for _, s := range syms {
			hc := huffEnc[s.cluster][s.sym]
			if hc.bits > 0 {
				bBuf |= uint64(hc.code) << uint(bBits)
				bBits += int(hc.bits)
				if bBits >= 32 {
					binary.LittleEndian.PutUint32(out[pos:], uint32(bBuf))
					pos += 4
					bBuf >>= 32
					bBits -= 32
				}
			}
			if s.nb > 0 {
				bBuf |= uint64(s.eb) << uint(bBits)
				bBits += int(s.nb)
				if bBits >= 32 {
					binary.LittleEndian.PutUint32(out[pos:], uint32(bBuf))
					pos += 4
					bBuf >>= 32
					bBits -= 32
				}
			}
		}
		for bBits >= 8 {
			out[pos] = byte(bBuf)
			pos++
			bBuf >>= 8
			bBits -= 8
		}
		bw.data = out[:pos]
		bw.buf = bBuf
		bw.bits = bBits
		return
	}
	cbuf := getANSBitChunkBuf(len(syms) * 2)
	defer putANSBitChunkBuf(cbuf)
	stack := cbuf.data
	state := uint32(ansSignature)
	ansSyms := ee.ansSyms
	invAlias := ee.invAlias
	logAlp := ee.ansLogAlp
	for i := len(syms) - 1; i >= 0; i-- {
		s := syms[i]
		if s.nb > 0 {
			stack = append(stack, ansBitChunk{val: s.eb, bits: s.nb})
		}
		es := ansSyms[int(s.cluster)<<logAlp+int(s.sym)]
		freq := es.freq
		if uint64(state) >= (uint64(freq) << 20) {
			stack = append(stack, ansBitChunk{val: state & 0xffff, bits: 16})
			state >>= 16
		}
		q, r := ansDivMod(state, freq, es.rcp)
		state = (q << ansLogTabSize) | uint32(invAlias[es.invOff+r])
	}
	cbuf.data = stack
	flushANSStackReg(bw, state, stack)
}
