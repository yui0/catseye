# mme2 — Mistral-Multimodal-Embed-1B のベクトル化と類似検索

[`mistralai/Mistral-Multimodal-Embed-1B`](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B)（画像・動画・多言語テキストを共通の 1024 次元空間に写す対照学習モデル、Apache-2.0）の
**画像とテキスト**を C で実装したものです。実行時に Python は不要で、元の `model.safetensors`（bf16）か、量子化したファイルを直接読みます。
動画（時間エンコーダ）は未対応です。

EmbeddingGemma 2（`eg2e`）とは構造が違うため、別ファイルにしています。汎用部品は `../catseye.h` にあります。

| | eg2e（EmbeddingGemma 2） | mme2（このモデル） |
|---|---|---|
| テキスト | 24 層・d512・双方向・平均プーリング | 14 層・d1792・**因果**・`</s>` の位置を使う |
| 画像 | 16 層 ViT・位置表 + 2D RoPE・3×3 平均 | 24 層 ViT・**2D RoPE**・2×2 結合・**最大値プーリング** |
| 位置 | 回転（前半/後半） | 回転（**隣接ペア**＝Llama 原型） |
| トークナイザー | SentencePiece 系 BPE | **byte-level BPE + Unicode 正規表現**（Tekken） |
| プロンプト | 検索用/文書用 | なし |
| 次元 | 768 | 1024 |

| ファイル | 内容 |
|---|---|
| `mme2.c` | コマンド。ベクトル表示、類似検索、画像キャッシュ、量子化。 |
| `mme2_embed.h` | 両タワー（テキスト 14 層・画像 24 層）と前処理（keep_ratio、cv2 の INTER_AREA 相当）。 |
| `mme2_tokenizer.h` | トークナイザー（HF と一致を確認済み）。 |
| `mme2_web.c`, `web/mme2.html`, `web/mme2_worker.js`, `web/mme2_models.json` | ブラウザ版（Emscripten）。 |
| `tools/mme2_tokenizer.py` | `tokenizer.json` を C 用の `.mm2t` に変換する。 |
| `tools/mme2_prune.py` | 語彙を絞る（モデルを小さくする最大の手段）。 |
| `tools/mme2_reference.py` | HF 実装（float32）の参照ベクトルを作る。 |
| `test_tok.c` | トークナイザーの照合用。 |

`../catseye.h` に足した共通部品: `cats_attention`（因果マスク付き。`cats_attention_bidir` はその薄いラッパー）、
`cats_rope_pairs` / `cats_rope_table_pairs`（隣接ペア方式の RoPE）、`cats_swiglu`、`cats_l2norm`、`cats_amax_rows`、`cats_st_get_f32`。

## 使い方

```bash
make mme2
huggingface-cli download mistralai/Mistral-Multimodal-Embed-1B --local-dir mme_hf     # 2.5 GB
python3 tools/mme2_tokenizer.py mme_hf/tokenizer.json mme.mm2t                        # テキスト検索に必要（1 回だけ）

./mme2 -m mme_hf vec photo.jpg                          # 1024 次元の単位ベクトル（-n 8 で先頭 8 個）
./mme2 -m mme_hf sim query.jpg a.jpg b.jpg c.jpg        # 画像で似た写真を探す
./mme2 -m mme_hf -k mme.mm2t sim "夕焼けの海" *.jpg      # 文章で写真を探す
./mme2 -m mme_hf -C photos.cache index *.jpg            # ベクトルを先に作って保存
```

`-s` は画像の長辺（既定 448。224〜1036 で精度が安定とされています）。計算量は大きさの 2 乗に比例します。
**画像のベクトルは `-s` によって変わる**（224 と 448 でコサイン 0.91）ので、比べる画像はすべて同じ値で作ってください（キャッシュは値ごとに分かれます）。
このモデルにプロンプトはありません。文章はそのまま埋め込みます。

## HTML で使うための小型化

重みの内訳（bf16 で 2.48 GB）: テキスト 783M（うち語彙表 235M）、画像 409M、動画 50M。小さくする手段は 4 つです。

0. （再学習なしで効くのは 2〜4 だけです。下の「どこまで小さくできるか」を見てください。）
1. **動画エンコーダを捨てる**（未対応のため。`quantize` と `mme2_prune.py` が自動で外す）。
2. **語彙を絞る**: `python3 tools/mme2_prune.py mme_hf pruned` で 131k → 約 39k 語（日英向け）。
3. **Q4_0 / Q3_0 に量子化**: `./mme2 -m pruned quantize q4/model.safetensors`（`-3` で Q3_0）。
4. **片方のタワーだけ出す**: `-T` で文章タワーを外す（画像どうしの検索用）、`-V` で画像タワーを外す。

```bash
python3 tools/mme2_prune.py mme_hf pruned                       # --ascii / --cjk で語彙数、--corpus で必須語、--all-latin で欧州語
./mme2 -m pruned quantize q4/model.safetensors                  # 画像 + 文章
./mme2 -m pruned -T quantize q4_img/model.safetensors           # 画像のみ
cp pruned/tokenizer.mm2t q4/
./mme2 -m q4 -k q4/tokenizer.mm2t sim "夕焼けの海" *.jpg        # -m に量子化版のフォルダを渡すだけ
```

| 構成 | サイズ |
|---|---|
| 元（bf16、動画込み） | 2480 MB |
| 語彙を絞った bf16 | 2054 MB |
| **Q4 画像 + 文章** | **578 MB** |
| Q3 画像 + 文章 | 450 MB |
| **Q4 画像のみ** | **231 MB** |
| Q3 画像のみ | 180 MB |
| Q3/Q4 混合 画像のみ（`-W` で前半 12 層だけ Q3） | 206 MB |
| Q4 文章のみ | 348 MB |
| Q3 文章のみ | 270 MB |

形式は GGML の Q4_0 / Q3_0 に近いもの（`../catseye.h`）。2 次元の重みだけを量子化し、正規化の重みと 4 次元のパッチ畳み込み（1.2 MB）は bf16 のままです。
safetensors のヘッダーに `Q4_0` / `Q3_0` 型を持つので、他のツールでは読めません（この C 実装専用）。

### どこまで小さくできるか

重みは画像 4.09 億・文章 5.48 億（語彙表を除く）で、Q4 なら 4.5 bit、Q3 なら 3.5 bit です。再学習なしで効くのは量子化だけでした。
**画像のみで約 180〜230 MB、文章を足すと約 450〜580 MB が、この方法の下限です。** 試して使えなかったものを残します。

- **層を間引く**: 画像の最後の 4 層を外すだけで、参照とのコサインが 0.98 → 0.57 に落ちました（8 層・12 層ではほぼ 0）。再学習が要ります。
- **語彙をさらに絞る**: 語彙表は 39k 語で約 39 MB しかなく、2 万語に絞っても文章モデルは 348 → 329 MB（英語の平均も 0.982 → 0.974）。効きません。
- **ファイルの圧縮**（gzip / brotli / xz）: Q4 で約 5%、Q3 では 1% 未満。
- **Q3 にする場所**: 種類（q/k/v/o、gate/up/down）による差は小さく、後半の層のほうが敏感でした（前半 12 層だけ Q3 なら 206 MB・平均 0.963、後半だけなら 0.939）。

画像どうしの検索なら Q3（180 MB）でも順位は保たれました（7 枚の画像で、類似度の順位相関 0.992・最近傍の一致 7/7、類似度の最大誤差は Q4 で 0.04、Q3 で 0.15）。
ただし少ない例での確認です。これ以上は、このモデルを蒸留・再学習して小さくする必要があります。

### 精度（HF 実装 float32 の出力とのコサイン類似度）

| | テキスト 英（25 文） | テキスト 日（15 文） | 画像（5 枚） |
|---|---|---|---|
| 元の bf16（この C 実装） | 1.0000 | 1.0000 | 1.0000 |
| 語彙を絞った bf16 | 平均 0.991（最小 0.955） | 1.0000 | （同じ） |
| Q4 | 平均 0.982（最小 0.950） | 平均 0.990（最小 0.985） | 0.965〜0.986 |
| Q3 | 平均 0.942（最小 0.889） | 平均 0.941（最小 0.893） | 0.862〜0.949 |

- 語彙を絞ると、日本語のトークン化は元と同じです。英語はまれな単語（例：gothic）が細かく分かれて少し外れます。`--ascii 50000`（語彙 約 5.9 万）で平均 0.995（約 +20 MB）。
- 簡単な意味検索（文章 → 画像 5 枚の順位）は、Q4・Q3 のどちらも元モデルと同じ順でした。ただし試したのは少数の例だけです。
- 画像の最終段だけ bf16 に戻すと上がります: `-K merging_layer,visual_projection`（約 +11 MB）で 0.976 → 0.984、
  さらに最初と最後の 2 層（`-K merging_layer,visual_projection,vision_model.layers.0.,vision_model.layers.1.,vision_model.layers.22.,vision_model.layers.23.`、約 +100 MB）で 0.989。
- `-W a,b` は、名前に a か b を含むテンソルだけ Q3_0 にして、残りを Q4_0 にします。
- `-F` は GGML 標準のスケール（速いが誤差が大きい）。


### 50〜100 MB にする（蒸留、Colab）

量子化だけでは画像 180 MB・文章 350 MB が下限です。`mme2_small.ipynb`（Colab、GPU）は、層を間引いて元モデルの出力ベクトルに合うよう再学習します
（`tools/mme2_distill.py`。ラベル不要、最後の 30% は Q4_0 の疑似量子化つき）。画像 24→8 層で約 80 MB、文章 14→3 層・語彙 2 万で約 87 MB の見込みです。
量子化は Q4_0（4.5bit）・Q3_0（3.5bit）・**Q2_0（2.5bit）**から選べます（`mme2 quantize` の `-3` / `-2`、`-W a,b`（Q3 にする名前）、`-Z a,b`（Q2 にする名前）。
`-3 -Z mlp` は「注意機構 Q3 + MLP Q2」）。Q2_0 は 32 個ずつのブロックに fp16 の尺度 1 つと 2bit 値 4 水準（±0.5d, ±1.5d）で、`../catseye.h` にあります。
画像の塔（8 層）の大きさと、**学習なしで量子化し直したときの**元（Q4 学習済みの bf16 復元）とのコサイン: Q4 80 MB・1.000、Q3 62 MB・0.956、
Q2 すべて 45 MB・0.015（崩れる）、Q3 + MLP Q2 50 MB・0.83、Q4 + MLP Q2 55 MB・0.84。Q2 を使うには、その精度に合わせた再学習（`--bits 2 --mlp-bits 2` など）が要ります。
1.58bit（3 値）は、同じ条件で重みの誤差が Q2 より大きい（0.46 対 0.39）ため入れていません。

**精度は未検証**です（ノートブックの手順 5・8 で、元モデルとのコサインと検索結果を確認してください）。画像は学習時と同じ長辺 224 で使います。

## ブラウザ版

```bash
source /root/image/emsdk/emsdk_env.sh
make web-mme2                      # mme2_web.js/.wasm（単スレッド）と mme2_web_mt.js/.wasm（pthread）
python3 web/serve.py               # COOP/COEP 付き（マルチスレッドに必要）→ http://localhost:8000/web/mme2.html
```

画像と文章は**別々のファイル**として読み込めます（`mme2w_load` が 1 ファイルずつ受け取り、画像用と文章用の 2 枠に入れる）。
画像どうしの検索だけなら 180〜230 MB で済み、文章検索を使うときにだけ文章モデル（270〜350 MB）を読み込みます。
`web/mme2_models.json` のパスに、次のように作ったファイルを置いてください。ページは初回に 1 度だけダウンロードして Cache API に保存します。

```bash
python3 tools/mme2_prune.py mme_hf pruned
./mme2 -m pruned -T quantize models/mme2_img_q4/model.safetensors                         # 画像 Q4
./mme2 -m pruned -T -3 quantize models/mme2_img_q3/model.safetensors                      # 画像 Q3
./mme2 -m pruned -T -W vision_model.layers.0.,vision_model.layers.1.,...,vision_model.layers.11. \
       quantize models/mme2_img_mix/model.safetensors                                       # 画像 前半だけ Q3
./mme2 -m pruned -V quantize models/mme2_txt_q4/model.safetensors                         # 文章 Q4（-3 で Q3）
cp pruned/tokenizer.mm2t models/mme2_txt_q4/
```
画像の長辺は既定 224（単スレッドの wasm で 1 枚 約 11 秒、448 だと約 41 秒。24 スレッドのネイティブ（Q4）では 448 で約 3 秒、224 で約 1 秒。別の重い処理と同時に測った値です）。
wasm とネイティブの出力は一致を確認しています（コサイン 1.000000）。

## 検証

```bash
# 参照（HF 実装、float32）。modeling_*.py と configuration_*.py をそのまま読み込むので、先に目を通してください。
python3 tools/mme2_reference.py mme_hf ref --text "a cat" "夕焼けの海" --image a.png b.png
./mme2 -m mme_hf -k mme.mm2t -t vec "a cat"        # ref/text_0.txt と比べる

# トークナイザー: 同じ行を HF の tokenizers と C で ID 比較
make test_tok && ./test_tok mme.mm2t < lines.txt
```

確認した範囲（元の bf16 モデル）: テキスト 5 文・画像 7 枚（縦長・横長・正方形・拡大・縦横混在・実写・合成）で参照とのコサインが 1.000000。
トークナイザーは日英・絵文字・結合文字・改行・タブ・全角・ランダム混合の 435 行で HF と ID が完全一致。

### トレリス符号化（`-X`）で 45〜57 MB にする

蒸留版（`models/mme2_img_small`・`mme2_txt_small`）を、[Majorana-1](https://huggingface.co/SyzygyResearch/Majorana-1) と同じ形式（ランダム符号 + ブロック Hadamard 回転 + 16×16 タイルごとの
16bit 状態のトレリス符号）で量子化し直します。再学習は要りません。`../inkling/majorana.h` の展開カーネルをそのまま使い、エンコーダ（`mj_encode.h`、タイルごとの Viterbi 探索）を新しく書きました。

```sh
./mme2 -m models/mme2_img_small -X 2.5 -j 12 quantize OUT_DIR/model.safetensors      # 画像: 約15分（12スレッド）
./mme2 -m models/mme2_txt_small -X 2.5 -j 12 quantize OUT_DIR/model.safetensors      # 文章: 約20分（語彙表の変換が7分）
```

`-X RATE` は 1 重みあたりのビット数（0.5〜2.5、0.25 刻み）、`-1` を付けると RATE を 1〜4 の整数にして 1 状態 1 重みの符号を使います。`-Q a,b` で名前に a か b を含む行列を Q4_0 のまま残せます。
トークン埋め込み表は 16 行ごとに回転するので、1 トークンの参照は 16 行ぶんの展開だけで済みます（約 0.1 ms）。

| モデル | 大きさ | 元の蒸留版（Q4）とのコサイン | 類似度の相関 | 最近傍の一致 |
|---|---|---|---|---|
| 画像 `mme2_img_small`（Q4） | 77 MB | 1 | 1 | 14/14 |
| **画像 `mme2_img_small_x25`**（2.5bit） | **43 MB** | 平均 0.967（最小 0.948） | 0.981 | 10/14 |
| 文章 `mme2_txt_small`（Q4） | 100 MB | 1 | 1 | 16/16 |
| **文章 `mme2_txt_small_x25`**（2.5bit） | **56 MB** | 平均 0.973（最小 0.946） | 0.982 | 15/16 |
| 画像 `mme2_img_small_x20`（2.0bit） | 36 MB | 平均 0.944（最小 0.923） | 0.981 | 10/14 |
| 文章 `mme2_txt_small_x20`（2.0bit） | 46 MB | 平均 0.934（最小 0.899） | 0.939 | 14/16 |

2.0bit は画像だけなら 2.5bit とほぼ同じ検索順位を保ちますが、文章は相関が 0.98 → 0.94 に落ちます。画像 36 + 文章 46 = 82 MB です。
画像と文章を合わせて約 100 MB（2.5bit）です。行列の SQNR は 2.5bit の理論限界 15.05 dB に対して 14.1 dB でした。確認は画像 14 枚（リポジトリ内の合成画像）と文章 16 文（日英）だけで、`tools/mme2_cmp.py` で再現できます。
画像の最近傍は似た画像（`paint_cat` と `paint_cat0499` など）が多く、入れ替わっています。蒸留版は Q4 の疑似量子化つきで学習してあるため、学習時から 2.5bit を想定すれば（`mme2_distill.py`）さらに上がるはずですが、未確認です。
長い系列（画像）は行列を一度だけ展開して通常の GEMM に渡し（速度は Q4 の約 1.25 倍の時間）、短い系列（文章）はタイルごとに展開しながら掛けます。wasm のビルドは通りましたが、ブラウザでは試していません。

### 校正つきの 2.0bit（`-H`）

文章の 2.0bit は、重みの二乗誤差ではなく「層の出力がどれだけずれるか」で符号化すると 2.5bit 並みになります。`-H FILE`（1 行 1 文のテキスト、`-k` が要る）を付けると、元モデルに文章を流して各行列の入力の二次モーメント H = E[xxᵀ] を集め、
16 列のタイルを符号化するたびにその誤差を右側の列へ送って補正します（GPTQ / LDLQ と同じ考え方）。ファイル形式とデコーダは変わりません。`-D` は H の減衰（既定 0.1）です。語彙埋め込みは入力統計がないので従来どおりです。

```sh
./mme2 -m models/mme2_txt_small -k models/mme2_txt_small/tokenizer.mm2t -H tools/mme2_calib_ja_en.txt -X 2.0 -j 12 quantize OUT_DIR/model.safetensors
```

| 文章モデル（日英 20 文、Q4 版との比較） | 大きさ | 平均コサイン | 最小 | 相関 | 最近傍の一致 |
|---|---|---|---|---|---|
| 2.0bit（従来） | 46 MB | 0.937 | 0.896 | 0.970 | 17/20 |
| 2.0bit + `-H`（`-D 0.01`） | 46 MB | 0.972 | 0.938 | 0.981 | 15/20 |
| **2.0bit + `-H`（`-D 0.1`）`mme2_txt_small_x20fb`** | **46 MB** | **0.973** | **0.951** | **0.984** | **18/20** |
| 2.0bit + `-H`（`-D 0.3`） | 46 MB | 0.973 | 0.947 | 0.980 | 18/20 |
| 2.5bit（従来） | 56 MB | 0.975 | 0.958 | 0.988 | 19/20 |

校正文は `tools/mme2_calib_ja_en.txt`（このリポジトリの README の日英 904 行、約 3.4 万トークン）で、評価の 20 文とは別です。行列ごとの SQNR は 11.4 → 約 10 dB に下がりますが、これは出力への影響を優先した結果です。
未確認: 評価は 20 文と Q4 版との一致だけで、正解ラベルでの検索精度ではありません。画像側（`-H` は文章タワーのみ）と校正文の量・種類による差も試していません。

## 制限

- 動画は未対応。
- 文章の中に `</s>` や `[INST]` など特殊トークンの文字列があっても、特殊トークンとしては扱わず普通の文字として分割します（HF は特殊トークンにする）。
- 文章は最大 8192 トークン（`mme2.c`）、wasm は 4096 トークン。
- 画像の前処理（縮小・拡大・縦横で向きが違う場合）は cv2 の `INTER_AREA` を自前で再現したものです（cv2 は不要）。7 枚（拡大と縦横混在を含む）で参照と一致を確認しています。
- 語彙を絞ったモデルは、日英以外の言語では精度が落ちます（`--all-latin` で欧州語を足せます）。
