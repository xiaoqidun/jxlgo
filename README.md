# JXLGo [![PkgGoDev](https://pkg.go.dev/badge/github.com/xiaoqidun/jxlgo)](https://pkg.go.dev/github.com/xiaoqidun/jxlgo)
高性能、全功能、纯 Go 语言 JXL 图像编解码库

# 安装指南
```shell
go get -u github.com/xiaoqidun/jxlgo
```

# 应用案例
[OFDGo](https://github.com/xiaoqidun/ofdgo)、[PDFGo](https://github.com/xiaoqidun/pdfgo)：使用 JXLGo 实现 OFD、PDF 中的图像编解码

# 解码图像
```go
package main

import (
	"image/png"
	"log"
	"os"

	"github.com/xiaoqidun/jxlgo"
)

func main() {
	file, err := os.Open("test.jxl")
	if err != nil {
		log.Fatal(err)
	}
	defer file.Close()
	img, err := jxlgo.Decode(file)
	if err != nil {
		log.Fatal(err)
	}
	out, err := os.Create("test.png")
	if err != nil {
		log.Fatal(err)
	}
	if err := png.Encode(out, img); err != nil {
		out.Close()
		log.Fatal(err)
	}
	if err := out.Close(); err != nil {
		log.Fatal(err)
	}
}
```

# 标准用法
```go
package main

import (
	"image"
	"image/png"
	"log"
	"os"

	_ "github.com/xiaoqidun/jxlgo"
)

func main() {
	file, err := os.Open("test.jxl")
	if err != nil {
		log.Fatal(err)
	}
	defer file.Close()
	img, _, err := image.Decode(file)
	if err != nil {
		log.Fatal(err)
	}
	out, err := os.Create("test.png")
	if err != nil {
		log.Fatal(err)
	}
	if err := png.Encode(out, img); err != nil {
		out.Close()
		log.Fatal(err)
	}
	if err := out.Close(); err != nil {
		log.Fatal(err)
	}
}
```

# 编码图像
```go
package main

import (
	"image/png"
	"log"
	"os"

	"github.com/xiaoqidun/jxlgo"
)

func main() {
	file, err := os.Open("test.png")
	if err != nil {
		log.Fatal(err)
	}
	defer file.Close()
	img, err := png.Decode(file)
	if err != nil {
		log.Fatal(err)
	}
	out, err := os.Create("test.jxl")
	if err != nil {
		log.Fatal(err)
	}
	if err := jxlgo.Encode(out, img, nil); err != nil {
		out.Close()
		log.Fatal(err)
	}
	if err := out.Close(); err != nil {
		log.Fatal(err)
	}
}
```

# 无损转码
```go
package main

import (
	"context"
	"log"
	"os"

	"github.com/xiaoqidun/jxlgo"
)

func main() {
	file, err := os.Open("test.jpg")
	if err != nil {
		log.Fatal(err)
	}
	defer file.Close()
	out, err := os.Create("test.jxl")
	if err != nil {
		log.Fatal(err)
	}
	if err := jxlgo.TranscodeJPEG(context.Background(), out, file, nil); err != nil {
		out.Close()
		log.Fatal(err)
	}
	if err := out.Close(); err != nil {
		log.Fatal(err)
	}
}
```

# 无损重建
```go
package main

import (
	"context"
	"log"
	"os"

	"github.com/xiaoqidun/jxlgo"
)

func main() {
	file, err := os.Open("test.jxl")
	if err != nil {
		log.Fatal(err)
	}
	defer file.Close()
	out, err := os.Create("test.jpg")
	if err != nil {
		log.Fatal(err)
	}
	if err := jxlgo.ReconstructJPEG(context.Background(), out, file, nil); err != nil {
		out.Close()
		log.Fatal(err)
	}
	if err := out.Close(); err != nil {
		log.Fatal(err)
	}
}
```

# 授权协议
本项目基于 [Apache License 2.0](https://github.com/xiaoqidun/jxlgo/blob/main/LICENSE) 协议开源，版权与署名声明详见 [NOTICE](https://github.com/xiaoqidun/jxlgo/blob/main/NOTICE) 文件