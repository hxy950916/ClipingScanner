# ClipingScanner

ClipingScanner 是一个基于 [CLIP](https://github.com/openai/CLIP) 的本地视频素材检索工具。它能够：

- 遍历指定文件夹内的所有视频文件；
- 按固定时间间隔抽帧；
- 通过 CLIP 模型将视频帧与文本描述映射到同一语义空间；
- 构建帧向量索引并将其持久化；
- 根据关键词搜索最匹配的画面或片段，并返回对应的时间戳。

## 安装依赖

```bash
pip install -r requirements.txt
```

> **提示**：建议使用具备 GPU 的环境来加速特征提取，CPU 亦可运行但速度较慢。

## 使用说明

### 构建索引

扫描视频文件夹并创建索引：

```bash
python main.py scan /path/to/videos --frame-interval 1.0 --batch-size 32 --index-dir ./index_store
```

- `--frame-interval` 控制抽帧频率（单位：秒）。
- `--batch-size` 控制一次送入模型的帧数量。
- `--index-dir` 指定索引文件的存储位置（默认 `./index_store`）。

### 关键词检索

```bash
python main.py query --index-dir ./index_store --text "要搜索的关键词" --top-k 5
```

默认会将时间接近的帧合并为一个片段。若需查看逐帧结果，可添加 `--no-aggregate`：

```bash
python main.py query --index-dir ./index_store --text "cat" --no-aggregate
```

命令会输出 JSON 数组，包含以下字段：

- `video`：视频文件路径；
- `start` / `end`：片段起止时间（秒）；
- `timestamp`：最具代表性的帧时间戳；
- `score`：CLIP 相似度得分（越高越匹配）。

## 项目结构

```
clippingscanner/
  feature_extractor.py   # CLIP 编码封装
  index_store.py         # 简单向量索引与持久化
  search_service.py      # 构建索引与检索流程
  video_scanner.py       # 视频遍历与抽帧
main.py                  # 命令行入口
requirements.txt         # 依赖清单
```

欢迎在此基础上扩展更多功能，例如镜头切分、向量数据库加速、可视化结果等。
