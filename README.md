# MathQuizPicGeneration

从一张简单数学题图片中恢复或生成题目配图。

项目默认采用“本地视觉优先，LLM 辅助”的策略：

1. 先对拍照图片做预处理：自动找纸面/题目区域、透视校正、内容裁剪、轻微旋转校正、去阴影、增强对比和锐化。
2. 如果题目图片里已经带有图形，再用 OpenCV 检测几何/边缘区域，裁剪题图并输出清理后的 PNG 和近似 SVG。
3. 即使已经检测到题图，也会继续 OCR 题干，判断是否要在原图基础上补线、分割、标注或做其他增强。
4. 如果没有检测到高置信度题图，则用本地 OCR 读取文本，并过滤页眉、页脚、水印、广告、答案解析等无关文字。
5. 文本会先尝试解析成 MathDiagram DSL，再编译成可绘制 JSON；DSL 失败时才回退到直接生成绘图 JSON。
6. 如果可用，会调用 `apikey.txt` 中的 DeepSeek API key，先进一步清洗题干，再辅助生成 DSL 或绘图 JSON。
7. 如果 OCR 或 LLM 不可用，会退回到本地规则解析器，支持三角形、矩形/正方形、圆、数轴、时钟、分数条等常见小学/初中题图。

## 安装

在项目目录中使用你已经创建好的 `PicGen` 环境：

```bash
conda activate PicGen
python -m pip install -r requirements.txt
```

可选：如果系统安装了 Tesseract，`pytesseract` 会作为 OCR 备选后端；没有也不影响主流程，项目会优先尝试 `rapidocr-onnxruntime`。

## 使用

```bash
conda activate PicGen
python -m mathquizpicgen path/to/question.png --out-dir outputs
```

常用参数：

```bash
python -m mathquizpicgen question.png -o outputs
python -m mathquizpicgen question.png -o outputs --no-preprocess
python -m mathquizpicgen question.png -o outputs --force-generate
python -m mathquizpicgen question.png -o outputs --no-llm
python -m mathquizpicgen question.png -o outputs --text-model deepseek-chat
python -m mathquizpicgen question.png -o outputs --vision-model your-vision-model
```

默认会启用拍照预处理；`--no-preprocess` 可关闭预处理，便于对比原图效果。  
`--force-generate` 会跳过自带题图检测，强制从题干生成图。  
`--no-llm` 会完全禁用 DeepSeek 调用，只使用本地 CV/OCR/规则。

## 输出

检测到题目自带图时：

- `preprocessed_question.png`：拍照校正和增强后的题目图。
- `preprocess_metadata.json`：预处理步骤和尺寸信息。
- `recovered_diagram_crop.png`：从原图裁出的题图，保真优先。
- `recovered_diagram_clean.png`：黑白清理版。
- `recovered_diagram.svg`：由轮廓近似得到的 SVG。
- `recovered_metadata.json`：检测框、置信度和策略说明。
- `augmented_diagram.png`：如果题干要求进一步画图，会在原题图基础上生成增强结果。
- `augmentation_metadata.json`：增强操作的结构化信息，例如网格行列数和计算结果。

没有检测到题目自带图时：

- `preprocessed_question.png`：拍照校正和增强后的题目图。
- `preprocess_metadata.json`：预处理步骤和尺寸信息。
- `generated_diagram.png`：生成的题图。
- `generated_diagram.svg`：同一图形的 SVG。
- `generated_dsl.json`：如果题干成功解析为 DSL，会输出高层数学图意图。
- `generated_spec.json`：可编辑的绘图 JSON。
- `extracted_problem.txt`：OCR/视觉模型得到的题干文本。
- `raw_ocr.txt`：过滤前的原始 OCR 文本。
- `text_filter_metadata.json`：保留和忽略的 OCR 行。
- `generated_metadata.json`：OCR、LLM、规则回退等运行信息。

## DeepSeek 配置

项目会读取当前目录下的 `apikey.txt`，不会把 key 写入输出文件。

默认文本模型为 `deepseek-chat`，也可以用环境变量或命令行覆盖：

```bash
export DEEPSEEK_TEXT_MODEL=deepseek-chat
export DEEPSEEK_BASE_URL=https://api.deepseek.com
python -m mathquizpicgen question.png -o outputs
```

如果你的 DeepSeek 兼容端点支持视觉输入，可以设置：

```bash
export DEEPSEEK_VISION_MODEL=your-vision-model
```

未设置视觉模型时，项目不会把图片发给 LLM，只会把 OCR 读出的文本发给文本模型生成绘图规格。

## MathDiagram DSL

项目在绘图 JSON 上方增加了一层 DSL，用来表达数学题意，而不是直接表达像素坐标。例如“4.2 厘米乘 2.4 厘米的长方形剪成边长 1 厘米的小正方形”会先表示为：

```json
{
  "intent": "cut_rectangle_into_squares",
  "entities": [
    {"id": "R", "kind": "rectangle", "attrs": {"length": 4.2, "width": 2.4, "unit": "cm"}}
  ],
  "operations": [
    {"kind": "cut_into_squares", "target": "R", "params": {"side": 1, "unit": "cm"}}
  ],
  "display": ["grid", "remainders", "count", "dimensions"]
}
```

然后本地 compiler 会确定性地算出 `floor(4.2 / 1) x floor(2.4 / 1) = 4 x 2 = 8`，再生成最终图。这样比让 LLM 直接输出所有线段坐标更稳定，也更容易检查错误。

## 生成测试图片

```bash
conda activate PicGen
python samples/make_sample_images.py
python -m mathquizpicgen samples/sample_with_diagram.png -o outputs/with_diagram --no-llm
python -m mathquizpicgen samples/sample_cut_rectangle_with_diagram.png -o outputs/cut_rectangle --no-llm
python -m mathquizpicgen samples/sample_text_only.png -o outputs/text_only --no-llm --force-generate
python -m mathquizpicgen samples/sample_text_with_noise.png -o outputs/text_with_noise --no-llm
python -m mathquizpicgen samples/sample_photo_with_diagram.png -o outputs/photo_with_diagram --no-llm
```

## 设计说明

- 自带题图恢复优先使用本地 CV，因为裁剪原图比重新绘制更快、更稳定，也能最大程度保留题目原始几何关系。
- 自带题图不会直接终止流程；系统会继续读取题干，当前已支持在长方形图上按“小正方形剪切/分割”类题意补出完整网格和剩余边条。
- 拍照预处理会优先尝试纸面四边形透视校正；如果候选纸面没有覆盖文字/线条，或透视后内容贴边疑似被裁切，会自动退回到内容裁剪、轻微 deskew 和阴影归一化。
- OCR 后会先用本地规则按数学符号、题干关键词、形状词和噪声词过滤文本；如果启用 DeepSeek，还会再做一次题干清洗。
- DSL 层负责表达数学图意图，`DiagramSpec` 层负责表达具体绘图 primitive，renderer 只负责最终 PNG/SVG。
- SVG 复原使用轮廓近似，适合线条图、几何图、数轴等简单题图；复杂图片仍以裁剪 PNG 为权威结果。
- 生成图形使用统一的 `DiagramSpec` JSON，中间结果可编辑，便于后续接入更强 OCR、视觉模型或专门的几何 DSL。
- LLM 只负责把题意转成结构化绘图规格，本地 renderer 负责最终出图，减少模型直接生成图片带来的不可控性。
