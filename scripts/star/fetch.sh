set -eu
fetch() {
 local url=$1 dir=$2
 shift 2
 for n in "$@"; do
   curl -fsSL --retry 4 --connect-timeout 12 "https://huggingface.co/$url/resolve/main/$n" -o "$dir/$n.tmp"
   mv -n "$dir/$n.tmp" "$dir/$n"
   echo "$dir/$n"
 done
}
fetch FacebookAI/roberta-base roberta-base config.json merges.txt tokenizer.json tokenizer_config.json vocab.json model.safetensors &
a=$!
fetch openai/clip-vit-large-patch14 ram/clip preprocessor_config.json config.json model.safetensors &
b=$!
wait $a; wait $b
