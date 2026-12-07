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

// Package jxlgo 高性能、全功能、纯 Go 语言 JXL 图像编解码库
package jxlgo

import (
	"encoding/binary"
	"image"
)

const (
	// FormatUnknown 表示未知封装格式
	FormatUnknown Format = iota
	// FormatCodestream 表示裸JXL码流格式
	FormatCodestream
	// FormatContainer 表示ISOBMFF JXL容器格式
	FormatContainer
)

const (
	// ColorSpaceRGB 表示三通道RGB色彩空间，配合黑色扩展通道时可表示CMYK
	ColorSpaceRGB ColorSpace = 0
	// ColorSpaceGray 表示灰度色彩空间
	ColorSpaceGray ColorSpace = 1
	// ColorSpaceXYB 表示绝对XYB色彩空间
	ColorSpaceXYB ColorSpace = 2
	// ColorSpaceUnknown 表示未知色彩空间
	ColorSpaceUnknown ColorSpace = 3
)

const (
	// WhitePointD65 表示CIE D65白点
	WhitePointD65 WhitePoint = 1
	// WhitePointCustom 表示自定义白点
	WhitePointCustom WhitePoint = 2
	// WhitePointE 表示CIE等能白点E
	WhitePointE WhitePoint = 10
	// WhitePointDCI 表示SMPTE ST 428-1 DCI白点
	WhitePointDCI WhitePoint = 11
)

const (
	// PrimariesSRGB 表示sRGB原色
	PrimariesSRGB Primaries = 1
	// PrimariesCustom 表示自定义原色
	PrimariesCustom Primaries = 2
	// PrimariesBT2100 表示ITU-R BT.2100原色
	PrimariesBT2100 Primaries = 9
	// PrimariesP3 表示DCI-P3原色
	PrimariesP3 Primaries = 11
)

const (
	// Transfer709 表示ITU-R BT.709传递函数
	Transfer709 TransferFunction = 1
	// TransferUnknown 表示未知传递函数
	TransferUnknown TransferFunction = 2
	// TransferLinear 表示线性传递函数
	TransferLinear TransferFunction = 8
	// TransferSRGB 表示IEC 61966-2-1 sRGB传递函数
	TransferSRGB TransferFunction = 13
	// TransferPQ 表示ITU-R BT.2100 PQ传递函数
	TransferPQ TransferFunction = 16
	// TransferDCI 表示SMPTE ST 428-1 DCI传递函数
	TransferDCI TransferFunction = 17
	// TransferHLG 表示ITU-R BT.2100 HLG传递函数
	TransferHLG TransferFunction = 18
)

const (
	// IntentPerceptual 表示感知渲染意图
	IntentPerceptual RenderingIntent = 0
	// IntentRelative 表示媒体相对色度渲染意图
	IntentRelative RenderingIntent = 1
	// IntentSaturation 表示饱和度渲染意图
	IntentSaturation RenderingIntent = 2
	// IntentAbsolute 表示ICC绝对色度渲染意图
	IntentAbsolute RenderingIntent = 3
)

const (
	// ExtraChannelAlpha 表示透明度通道
	ExtraChannelAlpha ExtraChannelType = 0
	// ExtraChannelDepth 表示深度通道
	ExtraChannelDepth ExtraChannelType = 1
	// ExtraChannelSpotColor 表示专色通道
	ExtraChannelSpotColor ExtraChannelType = 2
	// ExtraChannelSelectionMask 表示选区掩码通道
	ExtraChannelSelectionMask ExtraChannelType = 3
	// ExtraChannelBlack 表示CMYK黑色K通道
	ExtraChannelBlack ExtraChannelType = 4
	// ExtraChannelCFA 表示彩色滤光片阵列通道
	ExtraChannelCFA ExtraChannelType = 5
	// ExtraChannelThermal 表示热成像通道
	ExtraChannelThermal ExtraChannelType = 6
	// ExtraChannelNonOptional 表示不可忽略的未知扩展通道
	ExtraChannelNonOptional ExtraChannelType = 15
	// ExtraChannelOptional 表示可安全忽略的扩展通道
	ExtraChannelOptional ExtraChannelType = 16
)

const (
	// OrientationIdentity 表示无旋转无翻转
	OrientationIdentity Orientation = 1
	// OrientationFlipHorizontal 表示水平翻转
	OrientationFlipHorizontal Orientation = 2
	// OrientationRotate180 表示旋转180度
	OrientationRotate180 Orientation = 3
	// OrientationFlipVertical 表示垂直翻转
	OrientationFlipVertical Orientation = 4
	// OrientationTranspose 表示沿主对角线转置
	OrientationTranspose Orientation = 5
	// OrientationRotate90CW 表示顺时针旋转90度
	OrientationRotate90CW Orientation = 6
	// OrientationAntiTranspose 表示沿副对角线转置
	OrientationAntiTranspose Orientation = 7
	// OrientationRotate90CCW 表示逆时针旋转90度
	OrientationRotate90CCW Orientation = 8
)

const (
	// FrameRegular 表示常规输出帧
	FrameRegular FrameType = 0
	// FrameLF 表示低频参考帧
	FrameLF FrameType = 1
	// FrameReferenceOnly 表示仅用于补丁或混合的参考帧
	FrameReferenceOnly FrameType = 2
	// FrameSkipProgressive 表示不作渐进预览的常规输出帧
	FrameSkipProgressive FrameType = 3
)

const (
	// EncodingVarDCT 表示VarDCT变换编码模式
	EncodingVarDCT Encoding = 0
	// EncodingModular 表示Modular预测与可逆变换编码模式
	EncodingModular Encoding = 1
)

const (
	// BlendReplace 表示替换模式
	BlendReplace BlendMode = 0
	// BlendAdd 表示累加模式
	BlendAdd BlendMode = 1
	// BlendBlend 表示Alpha混合模式
	BlendBlend BlendMode = 2
	// BlendMulAdd 表示Alpha加权累加模式
	BlendMulAdd BlendMode = 3
	// BlendMul 表示相乘模式
	BlendMul BlendMode = 4
)

const (
	// FlagNoise 启用噪声合成阶段
	FlagNoise FrameFlags = 1 << 0
	// FlagPatches 启用补丁绘制阶段
	FlagPatches FrameFlags = 1 << 1
	// FlagSplines 启用样条曲线绘制阶段
	FlagSplines FrameFlags = 1 << 4
	// FlagUseLFFrame 启用独立LF帧
	FlagUseLFFrame FrameFlags = 1 << 5
	// FlagSkipAdaptiveLFSmoothing 跳过自适应LF平滑
	FlagSkipAdaptiveLFSmoothing FrameFlags = 1 << 7
)

const (
	// UpsamplingDefault 表示标准非分离默认上采样核
	UpsamplingDefault UpsamplingMode = 0
	// UpsamplingNearest 表示最近邻像素画上采样核
	UpsamplingNearest UpsamplingMode = 1
)

const (
	// ChromaSubsamplingNone 表示关闭YCbCr色度子采样
	ChromaSubsamplingNone ChromaSubsampling = 0
	// ChromaSubsampling444 表示YCbCr 4:4:4全色度采样
	ChromaSubsampling444 ChromaSubsampling = 1
	// ChromaSubsampling422 表示YCbCr 4:2:2水平半采样
	ChromaSubsampling422 ChromaSubsampling = 2
	// ChromaSubsampling440 表示YCbCr 4:4:0垂直半采样
	ChromaSubsampling440 ChromaSubsampling = 3
	// ChromaSubsampling420 表示YCbCr 4:2:0双向半采样
	ChromaSubsampling420 ChromaSubsampling = 4
)

const (
	// SampleUint8 表示8位无符号整数像素样本
	SampleUint8 SampleType = iota
	// SampleUint16 表示16位无符号整数像素样本
	SampleUint16
	// SampleFloat16 表示IEEE754半精度16位浮点像素样本
	SampleFloat16
	// SampleFloat32 表示IEEE754单精度32位浮点像素样本
	SampleFloat32
)

const (
	// PixelGray 表示单通道灰度交错布局
	PixelGray PixelLayout = iota
	// PixelGrayAlpha 表示灰度加透明度双通道交错布局
	PixelGrayAlpha
	// PixelRGB 表示红绿蓝三通道交错布局
	PixelRGB
	// PixelRGBA 表示红绿蓝加透明度四通道交错布局
	PixelRGBA
	// PixelBGR 表示蓝绿红三通道交错布局
	PixelBGR
	// PixelBGRA 表示蓝绿红加透明度四通道交错布局
	PixelBGRA
	// PixelCMYK 表示青品黄黑四通道交错布局
	PixelCMYK
	// PixelARGB 表示透明度与红绿蓝四通道交错布局
	PixelARGB
	// PixelABGR 表示透明度与蓝绿红四通道交错布局
	PixelABGR
	// PixelRGBX 表示红绿蓝加填充字节四通道交错布局
	PixelRGBX
	// PixelBGRX 表示蓝绿红加填充字节四通道交错布局
	PixelBGRX
	// PixelCMYKA 表示青品黄黑加透明度五通道交错布局
	PixelCMYKA
)

const (
	// StreamNeedMoreInput 表示增量流式解码器需要更多输入字节
	StreamNeedMoreInput StreamStatus = iota
	// StreamBasicInfo 表示已解析出图像基础元信息与容器头
	StreamBasicInfo
	// StreamPreview 表示已解码出内嵌预览帧画面
	StreamPreview
	// StreamProgressive 表示已有可用的渐进低分辨率或部分解码画面
	StreamProgressive
	// StreamFrame 表示动画流中已有新的一帧可见画面完整解码就绪
	StreamFrame
	// StreamComplete 表示完整图像或动画全部帧已解码就绪
	StreamComplete
)

// Format 表示JXL封装格式
type Format uint8

// ColorSpace 表示图像色彩空间类型
type ColorSpace uint32

// WhitePoint 表示CIE标准白点
type WhitePoint uint32

// Primaries 表示三原色色度坐标
type Primaries uint32

// TransferFunction 表示传递函数特性
type TransferFunction uint32

// RenderingIntent 表示ICC渲染意图
type RenderingIntent uint32

// ExtraChannelType 表示扩展通道语义类型
type ExtraChannelType uint32

// Orientation 表示EXIF图像方向（1至8）
type Orientation uint8

// FrameType 表示帧类型
type FrameType uint8

// Encoding 表示帧编码模式
type Encoding uint8

// BlendMode 表示帧混合模式
type BlendMode uint8

// FrameFlags 表示帧特征标志位集合
type FrameFlags uint64

// UpsamplingMode 表示编码端写入的上采样核预设模式
type UpsamplingMode uint8

// ChromaSubsampling 表示非JPEG光栅编码时的YCbCr色度子采样模式
type ChromaSubsampling uint8

// SampleType 表示交错像素缓冲的通道数值存储类型
type SampleType uint8

// PixelLayout 表示交错像素缓冲的通道排列布局
type PixelLayout uint8

// StreamStatus 表示增量推送流式解码器的当前状态
type StreamStatus uint8

// XYChromaticity 表示CIE xy色度坐标
type XYChromaticity struct {
	X float64
	Y float64
}

// BitDepth 表示通道样本位深与浮点指数位宽
type BitDepth struct {
	FloatSample   bool
	BitsPerSample uint32
	ExpBits       uint32
}

// ExtraChannelInfo 描述单个扩展通道的元数据
type ExtraChannelInfo struct {
	Type            ExtraChannelType
	BitDepth        BitDepth
	DimShift        uint32
	Name            string
	AlphaAssociated bool
	SpotColor       [4]float32
	CFAChannel      uint32
}

// ColorEncoding 描述图像色彩编码配置
type ColorEncoding struct {
	WantICC          bool
	ColorSpace       ColorSpace
	WhitePoint       WhitePoint
	CustomWhite      XYChromaticity
	Primaries        Primaries
	CustomRed        XYChromaticity
	CustomGreen      XYChromaticity
	CustomBlue       XYChromaticity
	HaveGamma        bool
	Gamma            float64
	TransferFunction TransferFunction
	RenderingIntent  RenderingIntent
}

// ToneMapping 描述HDR色调映射参数
type ToneMapping struct {
	IntensityTarget float32
	MinNits         float32
	RelativeToMax   bool
	LinearBelow     float32
}

// OpsinInverseMatrix 描述XYB逆变换矩阵与偏置参数
type OpsinInverseMatrix struct {
	Matrix             [9]float32
	OpsinBias          [3]float32
	QuantBias          [3]float32
	QuantBiasNumerator float32
}

// UpsamplingWeights 描述码流头中的自定义2x、4x与8x上采样滤波器权重
type UpsamplingWeights struct {
	Up2 [15]float32
	Up4 [55]float32
	Up8 [210]float32
}

// AnimationHeader 描述动画时基与循环次数
type AnimationHeader struct {
	TPSNumerator   uint32
	TPSDenominator uint32
	NumLoops       uint32
	HaveTimecodes  bool
}

// PreviewHeader 描述内嵌预览图尺寸
type PreviewHeader struct {
	Width  uint32
	Height uint32
}

// BlendingInfo 描述颜色或扩展通道的混合方式
type BlendingInfo struct {
	Mode         BlendMode
	AlphaChannel uint32
	Clamp        bool
	Source       uint8
}

// RestorationFilter 描述Gaborish与EPF恢复滤波参数
type RestorationFilter struct {
	Gaborish        bool
	GabCustom       bool
	GabWeights      [3][2]float32
	EPFIters        uint8
	EPFSharpCustom  bool
	EPFSharpLUT     [8]float32
	EPFWeightCustom bool
	EPFChannelScale [3]float32
	EPFSigmaCustom  bool
	EPFQuantMul     float32
	EPFPass0Scale   float32
	EPFPass2Scale   float32
	EPFBorderSADMul float32
	EPFSigmaModular float32
}

// PassesInfo 描述帧的多Pass渐进配置
type PassesInfo struct {
	NumPasses  uint32
	NumDS      uint32
	Shift      []uint8
	Downsample []uint32
	LastPass   []uint32
}

// Box 表示容器中的一个顶层盒
type Box struct {
	Type       [4]byte
	Compressed bool
	Data       []byte
}

// FrameIndexEntry 表示jxli帧索引盒中的单条关键帧记录
type FrameIndexEntry struct {
	OffsetDelta uint64
	Duration    uint64
	FrameCount  uint64
}

// FrameIndex 表示jxli帧索引盒内容
type FrameIndex struct {
	TNum    uint32
	TDen    uint32
	Entries []FrameIndexEntry
}

// GainMap 表示ISO/IEC 18181-2:2026 jhgm HDR增益图盒内容
type GainMap struct {
	Version          uint8
	Metadata         []byte
	HasAltColor      bool
	AltColorEncoding ColorEncoding
	AltICC           []byte
	Codestream       []byte
}

// GainMapMetadata 描述ISO/IEC 21496-1 HDR增益图元数据参数
type GainMapMetadata struct {
	MinimumVersion       uint16
	Version              uint16
	MultiChannel         bool
	UseBaseColorSpace    bool
	BackwardDirection    bool
	UseCommonDenominator bool
	BaseHDRHeadroom      float64
	AltHDRHeadroom       float64
	GainMapMin           [3]float64
	GainMapMax           [3]float64
	Gamma                [3]float64
	BaseOffset           [3]float64
	AltOffset            [3]float64
}

// ColorManagementSystem 定义外部或内置色彩管理系统转换Interface，用于处理CLUT或CMYK等复杂ICC配置
type ColorManagementSystem interface {
	// Transform 将输入通道平面（前numColor个为主色通道）从源色彩配置转换至目标色彩配置
	// 入参: srcCE 源色彩编码, srcICC 源ICC配置字节, dstCE 目标色彩编码, dstICC 目标ICC配置字节, planes 输入通道平面切片, numColor 源主色通道数
	// 返回: [][]float32 转换后的通道平面切片, bool 是否成功完成色彩转换
	Transform(srcCE ColorEncoding, srcICC []byte, dstCE ColorEncoding, dstICC []byte, planes [][]float32, numColor int) ([][]float32, bool)
}

// Info 描述JXL文件或码流的完整元信息
// Format与Level标识封装格式与容器档次，Width与Height为应用方向变换后的显示尺寸，CodedWidth与CodedHeight为原始编码尺寸，IntrinsicWidth与IntrinsicHeight为固有显示尺寸，Orientation描述EXIF方向
// BitDepth、Modular16Bit、XYBEncoded、ColorEncoding、ICCProfile、ToneMapping、OpsinInverseMatrix、UpsamplingWeights与ExtraChannels描述色彩、位深与通道布局
// HavePreview与Preview、HaveAnimation与Animation描述预览与动画时序，Exif、ExifTIFFOffset、Exifs、ExifTIFFOffsets、XML、JUMBF、FrameIndex、GainMap、HasJPEGReconstruct与Boxes保留容器元数据与JPEG重建标识
type Info struct {
	Format             Format
	Level              uint8
	Width              int
	Height             int
	CodedWidth         int
	CodedHeight        int
	IntrinsicWidth     int
	IntrinsicHeight    int
	Orientation        Orientation
	BitDepth           BitDepth
	Modular16Bit       bool
	XYBEncoded         bool
	ColorEncoding      ColorEncoding
	ICCProfile         []byte
	ToneMapping        ToneMapping
	OpsinInverseMatrix OpsinInverseMatrix
	UpsamplingWeights  *UpsamplingWeights
	ExtraChannels      []ExtraChannelInfo
	HavePreview        bool
	Preview            PreviewHeader
	HaveAnimation      bool
	Animation          AnimationHeader
	Exif               []byte
	Exifs              [][]byte
	ExifTIFFOffset     uint32
	ExifTIFFOffsets    []uint32
	XML                [][]byte
	JUMBF              [][]byte
	FrameIndex         *FrameIndex
	GainMap            *GainMap
	HasJPEGReconstruct bool
	Boxes              []Box
}

// FrameInfo 描述单帧头部的摘要信息
type FrameInfo struct {
	Type           FrameType
	Encoding       Encoding
	Flags          FrameFlags
	DoYCbCr        bool
	JPEGUpsampling [3]uint8
	Upsampling     uint32
	ECUpsampling   []uint32
	GroupSizeShift uint8
	Width          int
	Height         int
	X0             int
	Y0             int
	HaveCrop       bool
	Duration       uint32
	Timecode       uint32
	IsLast         bool
	Name           string
	Blend          BlendingInfo
	ECBlend        []BlendingInfo
	Passes         PassesInfo
}

// Limits 限制单次操作可消耗的输入字节、像素数与工作内存，零值表示不额外设限
// MaxInputBytes限制压缩输入字节数，MaxPixels限制解码或编码像素总数，MaxMemoryBytes限制工作内存与容器解压载荷字节上限
type Limits struct {
	MaxInputBytes  uint64
	MaxPixels      uint64
	MaxMemoryBytes uint64
}

// Diagnostic 记录解码过程中产生的非致命诊断信息
// Offset为触发诊断处在输入容器或码流中的字节偏移，Message描述具体告警或未识别盒类型原因
type Diagnostic struct {
	Offset  int64
	Message string
}

// DecodeOptions 指定解码并发、方向、色彩与资源上限配置
// Workers限制并发Goroutine数量（零值自动按GOMAXPROCS选择），Limits指定输入、像素与内存上限，KeepOrientation为真时保留原始编码方向不旋转翻转
// SkipPreview为真时跳过内嵌预览帧解码，RenderSpotColor为真时将专色通道叠加合成至主画面，Uncoalesced为真时输出未合成的原始图层或帧
// UnpremultiplyAlpha为真时将预乘Alpha色彩还原为非预乘Alpha，AllowPartialFiles为真时允许容错解码截断或不完整码流，StrictLevel为真时按ISO/IEC 18181-3严格校验Level 5/10上限，MaxPasses限制渐进帧最多解码Pass数，Downsampling按目标下采样倍率（2、4或8）提前停止解码，ProgressiveDetail控制PushDecoder渐进事件精细度（0默认里程碑、1仅帧级、2至5递增至分组级），Crop在输出坐标系下指定非空裁剪区域以启用局部ROI解码
// OutputColorEncoding、OutputICCProfile、DisplayNits与CMS控制目标色彩空间转换、目标ICC输出、HDR色调映射及外部色彩管理系统，Warning接收非致命诊断回调
type DecodeOptions struct {
	Workers             int
	Limits              Limits
	KeepOrientation     bool
	SkipPreview         bool
	RenderSpotColor     bool
	Uncoalesced         bool
	UnpremultiplyAlpha  bool
	AllowPartialFiles   bool
	StrictLevel         bool
	MaxPasses           int
	Downsampling        uint32
	ProgressiveDetail   int
	Crop                image.Rectangle
	OutputColorEncoding *ColorEncoding
	OutputICCProfile    []byte
	DisplayNits         float32
	CMS                 ColorManagementSystem
	Warning             func(Diagnostic)
}

// Spline 描述编码用矢量样条曲线（ISO/IEC 18181-1 Annex K.3）
type Spline struct {
	Points     [][2]float64
	ColorX     [32]float64
	ColorY     [32]float64
	ColorB     [32]float64
	Sigma      [32]float64
	QuantDelta int32
}

// PatchPlacement 描述单个补丁在主画布上的绘制目标位置与混合模式
type PatchPlacement struct {
	X     int
	Y     int
	Blend BlendMode
	Clamp bool
}

// PatchSpec 描述一组引用补丁源图块及其绘制位置列表（ISO/IEC 18181-1 Annex K.2）
type PatchSpec struct {
	Source     *Raster
	Placements []PatchPlacement
}

// EncodeOptions 指定图像编码模式、质量、封装格式与元数据配置
// Format选择裸码流或容器封装（携带元数据或特定选项时自动封装为容器），Lossless、Modular、ModularXYB与ChromaSubsampling控制无损、Modular及色彩编码模式
// Distance、AlphaDistance、ECDistance、Quality、Effort与DecodingSpeed调节压缩质量、算力与解码速度档位，Progressive、ProgressiveAC、QProgressiveAC、ProgressiveDC、UseLFFrame、CenterFirst与CenterPoint控制渐进解码与中心优先顺序
// GroupSize、GroupSizeShift、Upsampling、ECUpsampling、AlreadyDownsampled、UpsamplingMode与UpsamplingWeights设置分组与上采样，DiscardInvisible与PremultiplyAlpha控制透明通道预处理
// BitDepth、Orientation、IntrinsicWidth与IntrinsicHeight指定位深、显示方向与固有尺寸，ColorEncoding、ICCProfile、ToneMapping、OpsinInverseMatrix、RestorationFilter、Preview、Splines、Patches、PhotonNoiseISO与NoiseLUT配置色彩、滤波与合成特性
// Level、Exif、Exifs、ExifTIFFOffset、ExifTIFFOffsets、XML、JUMBF、GainMap、ExtraBoxes、CompressMeta、BrotliEffort、IncludeIndex与PartialCodestreamSize控制容器元数据与分片布局，Workers与Limits限制并发和资源上限
type EncodeOptions struct {
	Format                Format
	Lossless              bool
	Modular               bool
	ModularXYB            bool
	ChromaSubsampling     ChromaSubsampling
	Distance              float32
	AlphaDistance         float32
	ECDistance            []float32
	Quality               float32
	Effort                int
	DecodingSpeed         int
	Progressive           bool
	ProgressiveAC         bool
	QProgressiveAC        bool
	ProgressiveDC         uint8
	GroupSize             int
	GroupSizeShift        int
	Upsampling            uint32
	ECUpsampling          []uint32
	AlreadyDownsampled    bool
	UpsamplingMode        UpsamplingMode
	UpsamplingWeights     *UpsamplingWeights
	DiscardInvisible      bool
	PremultiplyAlpha      bool
	BitDepth              BitDepth
	Orientation           Orientation
	IntrinsicWidth        int
	IntrinsicHeight       int
	ColorEncoding         *ColorEncoding
	ICCProfile            []byte
	ToneMapping           *ToneMapping
	OpsinInverseMatrix    *OpsinInverseMatrix
	RestorationFilter     *RestorationFilter
	Preview               *Raster
	CenterFirst           bool
	CenterPoint           *image.Point
	PhotonNoiseISO        float32
	NoiseLUT              *[8]float32
	Splines               []Spline
	Patches               []PatchSpec
	UseLFFrame            bool
	Level                 uint8
	Exif                  []byte
	Exifs                 [][]byte
	ExifTIFFOffset        uint32
	ExifTIFFOffsets       []uint32
	XML                   [][]byte
	JUMBF                 [][]byte
	CompressMeta          bool
	BrotliEffort          int
	GainMap               *GainMap
	ExtraBoxes            []Box
	IncludeIndex          bool
	PartialCodestreamSize int
	Workers               int
	Limits                Limits
}

// JPEGTranscodeOptions 指定JPEG比特级无损转码为JXL容器的选项
// UseCfL对4:4:4 JPEG启用色度亮度相关性预测压缩，SkipReconstruction省略jbrd重建盒仅输出无损像素转码流
// CompressMeta控制是否使用Brotli压缩提取出的EXIF与XMP元数据盒，BrotliEffort指定jbrd重建盒、压缩元数据盒及压缩扩展盒的Brotli压缩等级（0使用默认等级），ExtraBoxes附加自定义顶层容器盒，PartialCodestreamSize大于0时按分片写入jxlp盒
// Workers限制VarDCT重建编码并发Goroutine数量（零值自动选择），Limits限制输入字节、像素数与工作内存上限
type JPEGTranscodeOptions struct {
	UseCfL                bool
	SkipReconstruction    bool
	CompressMeta          bool
	BrotliEffort          int
	ExtraBoxes            []Box
	PartialCodestreamSize int
	Workers               int
	Limits                Limits
}

// Frame 表示动画或多图层图像中的单帧数据、时序、混合与单帧编码覆盖配置
type Frame struct {
	Raster          *Raster
	Image           image.Image
	Duration        uint32
	Timecode        uint32
	Name            string
	Blend           BlendingInfo
	ECBlend         []BlendingInfo
	SaveAsReference uint8
	X0              int
	Y0              int
	Options         *EncodeOptions
}

// Animation 表示完整的多帧JXL动画序列
type Animation struct {
	Info   Info
	Frames []Frame
}

// PixelFormat 描述交错像素缓冲的样本类型、通道布局、字节序与预乘Alpha约定
// ByteOrder为nil时默认采用binary.LittleEndian，Premultiplied仅在含Alpha通道布局中生效
type PixelFormat struct {
	SampleType    SampleType
	Layout        PixelLayout
	ByteOrder     binary.ByteOrder
	Premultiplied bool
}

// PixelBuffer 表示紧凑或自定义行步长的交错像素缓冲区
// Stride为每行字节数（零值自动按Width与单像素字节数计算），Data为空时PackTo会自动分配，ColorEncoding与ICCProfile供编码输入携带色彩描述
type PixelBuffer struct {
	Format        PixelFormat
	Width         int
	Height        int
	Stride        int
	Data          []byte
	ColorEncoding *ColorEncoding
	ICCProfile    []byte
}

// GainMapEncodeOptions 指定从SDR与HDR光栅自动生成ISO/IEC 21496-1增益图的编码配置
// MultiChannel启用三通道彩色增益图，UseBaseColorSpace指定在基底色域计算增益，BackwardDirection指定反向增益编码方向，Downsample指定增益图下采样倍率（0或1表示全分辨率）
// BitDepth指定增益图整数采样位深（0默认8，支持8至16），Gamma、BaseOffset与AltOffset配置对数增益映射曲线与防除零偏移，BaseHeadroom与AltHeadroom可显式覆写对数动态范围余量，Distance与Lossless控制内嵌增益图JXL码流压缩质量
type GainMapEncodeOptions struct {
	MultiChannel      bool
	UseBaseColorSpace bool
	BackwardDirection bool
	Downsample        int
	BitDepth          uint32
	Gamma             float64
	BaseOffset        float64
	AltOffset         float64
	BaseHeadroom      float64
	AltHeadroom       float64
	Distance          float32
	Lossless          bool
}
