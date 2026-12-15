# 工作台离线分词器

[DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6) 固定在提交 `314113f8a7dadb388215396ba5fbee2c610a04d6`。保留上游 [MIT 许可](LICENSE)。本地许可文本仅统一换行符。仅打包分词词表及配置，不包含模型权重。Agent 通过 `importlib.resources` 读取本地压缩文件，解压后先校验 SHA-256，再调用 uv 锁定的 `tokenizers`，不访问模型仓库。

| 上游文件 | Git blob SHA-1 | 原始文件 SHA-256 |
| --- | --- | --- |
| tokenizer.json | `6a15814dd25c934028034531da744c689f87ff21` | `c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b` |
| LICENSE | `d62e3bef9f054f21b7fc616365850fbf879a99ff` | `f2c6c602815669d292889e5be8c802f2ed950653b77999b1584e8e6aed25d040` |

如需从上游复现，在本目录运行以下命令。正常安装和运行不执行此步骤。

```sh
base=https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/314113f8a7dadb388215396ba5fbee2c610a04d6
curl -fsSL "$base/tokenizer.json" -o tokenizer.json
curl -fsSL "$base/LICENSE" -o LICENSE
uv run python - <<'PY'
import gzip
from hashlib import sha256
from pathlib import Path

source = Path("tokenizer.json")
data = source.read_bytes()
assert sha256(data).hexdigest() == "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
assert sha256(Path("LICENSE").read_bytes()).hexdigest() == "f2c6c602815669d292889e5be8c802f2ed950653b77999b1584e8e6aed25d040"
Path("tokenizer.json.gz").write_bytes(gzip.compress(data, compresslevel=9, mtime=0))
license_path = Path("LICENSE")
license_path.write_text(license_path.read_text().rstrip() + "\n")
source.unlink()
PY
```
