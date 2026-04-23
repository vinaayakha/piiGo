package main

import (
	"flag"
	"fmt"
	"log"
	"os"

	"github.com/vinaayakha/piiGo"
)

func main() {
	artifacts := flag.String("artifacts", "./artifacts", "artifacts dir (onnx + config)")
	ortLib := flag.String("ort-lib", os.Getenv("PIIGO_ORT_LIB"), "path to libonnxruntime")
	text := flag.String("text", "Alice was born on 1990-01-02 and lives at 1 Main St. Email alice@example.com or call 415-555-0101.", "input text")
	flag.Parse()

	f, err := pii.New(pii.Config{
		ArtifactsDir: *artifacts,
		ORTLibPath:   *ortLib,
	})
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()

	r, err := f.Predict(*text)
	if err != nil {
		log.Fatal(err)
	}
	runes := []rune(r.Text)
	fmt.Printf("text: %s\n", r.Text)
	for _, e := range r.Entities {
		fmt.Printf("  [%s] %q (%d..%d)\n", e.Label, string(runes[e.Start:e.End]), e.Start, e.End)
	}
}
