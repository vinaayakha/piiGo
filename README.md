# piiGo

Go client for [`openai/privacy-filter`](https://huggingface.co/openai/privacy-filter), running on CPU via ONNX Runtime.

Detects PII spans in text: `account_number`, `private_address`, `private_date`, `private_email`, `private_person`, `private_phone`, `private_url`, `secret`.

## Install

```bash
go get github.com/vinaayakha/piiGo
```

You also need the ONNX Runtime shared library on the host:

- macOS: `brew install onnxruntime` (gives `/opt/homebrew/lib/libonnxruntime.dylib`)
- Linux: download a release from [microsoft/onnxruntime](https://github.com/microsoft/onnxruntime/releases), extract `libonnxruntime.so`.
- Windows: use the `onnxruntime.dll` from the same releases.

## Export the model (one-time)

```bash
pip install torch safetensors tiktoken huggingface_hub onnx
python scripts/export_onnx.py --out artifacts
```

Produces `artifacts/` with `privacy_filter.onnx`, `config.json`, `viterbi_calibration.json`, `encoding.txt`. Ship this dir alongside your Go binary.

## Use

```go
package main

import (
    "fmt"
    "log"

    "github.com/vinaayakha/piiGo"
)

func main() {
    f, err := pii.New(pii.Config{
        ArtifactsDir: "./artifacts",
        ORTLibPath:   "/opt/homebrew/lib/libonnxruntime.dylib",
    })
    if err != nil { log.Fatal(err) }
    defer f.Close()

    r, err := f.Predict("Email alice@example.com or call 415-555-0101.")
    if err != nil { log.Fatal(err) }

    runes := []rune(r.Text)
    for _, e := range r.Entities {
        fmt.Printf("%s: %s\n", e.Label, string(runes[e.Start:e.End]))
    }
}
```

`ORTLibPath` can be left empty if `PIIGO_ORT_LIB` env var is set, or if the library is on the dynamic-loader path.

## API

```go
type Config struct {
    ArtifactsDir string // required
    ORTLibPath   string // optional, else $PIIGO_ORT_LIB
}

type Entity struct {
    Label string // one of span class names above
    Start int    // inclusive rune offset into Result.Text
    End   int    // exclusive rune offset
}

type Result struct {
    Text     string
    Entities []Entity
}

func New(cfg Config) (*Filter, error)
func (*Filter) Predict(text string) (*Result, error)
func (*Filter) Close() error
```

## Notes

- CPU only. Inference cost scales with seq length and MoE expert count; short text (<512 tokens) is fast.
- Longer text is chunked by `default_n_ctx` from the model config.
- `Filter.Predict` is safe for concurrent use only if the underlying ONNX Runtime build permits; serialize calls if unsure.
- Entity offsets are **rune** indices into `Result.Text`, not byte indices. If the tokenizer round-trips the input (typical for ASCII), `Result.Text == input`.

## License

Model weights and this code are subject to the upstream [privacy-filter](https://huggingface.co/openai/privacy-filter) license.
