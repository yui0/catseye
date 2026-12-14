# ACE Music V1 Flash

[ACE Music](https://acemusic.ai) V1 Flashで、曲の説明から48 kHzのステレオWAVを生成します。4ビットのループ付き言語モデル、DiT、音声デコーダーをC11で実行します。推論はCPUで行います。共通の行列演算、注意機構、Gated DeltaNet、Safetensors、NumPy入力、逆STFTには `../catseye.h` を使います。

## ビルドと生成

リトルエンディアンのPOSIX環境で、CコンパイラとGNU Makeを使います。OpenMPで使うスレッド数の既定は、利用可能な論理CPU数の半分です。端数は切り捨て、最低1スレッドにします。`OMP_NUM_THREADS` や `-j N` で変更できます。ハイパースレッディングのCPUで論理CPU数まで増やしても、全体では遅くなることがあります（Xeon E5-2697 v2・24論理CPUでは、12スレッドより全体で1.5倍遅くなりました）。OpenMPがない場合は `make OPENMP=` でビルドできます。

```sh
cd ace-music
make
./ace-music generate --duration 4 -- \
  'Gentle jazz piano with upright bass and brushed drums, instrumental' jazz.wav
```

`--duration` は0.08〜600秒です。通常は言語モデルが終端を出すと指定より短くなります。`--exact-duration` を付けると指定の長さまで生成します。音声は40 ms単位です。長い曲では、直前の約10秒を引き継いで次の区間を生成します。`--seed` で乱数を指定できます。CPUでは曲の長さとDiTのステップ数に応じて時間がかかります。`--steps` の既定は15です。8ステップでも約2倍速く、潜在表現の差は30ステップ比で約6%（15ステップでは約2%）です。動作確認の短い出力には `--duration 0.16 --steps 1` を使えます。

90秒の曲を作る例です。

```sh
./ace-music generate --duration 90 --exact-duration -- \
  'Warm ambient jazz with piano, upright bass and a slowly developing melody' jazz-90s.wav
```

言語モデルがテンポ、調、拍子を含む曲の計画を立て、生成した項目を音楽トークン生成とDiTに渡します。歌詞を省略すると、曲の長さに合わせた定型の仮歌詞（日本語または英語）を歌います。説明に `japan`・`anime`・`アニメ` などがあれば日本語になります（`--language` で指定も可）。自分の歌詞は `--lyrics` で渡してください。インストにするには `--instrumental` を付けるか、説明に `instrumental` と書きます（このとき言語モデルにもDiTにも `[Instrumental]` が渡されます）。歌詞付きの曲にはUTF-8の歌詞ファイルを渡し、日本語の歌詞には `--language ja` を指定します。

```sh
./ace-music generate --lyrics lyrics.txt --language ja --duration 10 -- \
  '1990s Japanese anime opening with an energetic female lead, electric guitars and bright synths' anime-vocal.wav
```

## モデル

既定のモデルディレクトリは `models/` です。`--models DIR` で変更できます。配布元は [ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/tree/main) です。

| ローカルの配置先 | ファイルと形式 |
| --- | --- |
| `models/lm/` | 公式 `lm-mlx-4bit/` の `model.safetensors`、`tokenizer.json`、`loop/weights.safetensors`。約1.1 GB |
| `models/dit/` | `weights.safetensors`（CatseyeのQ4とMajorana v4_200の変換版で約1.48 GB）、公式 `dit/tokenizer/tokenizer.json` |
| `models/decoder-q8.safetensors` | 公式音声デコーダーの大きな畳み込み核をQ8_0にしたもの。195 MB。FP16版との波形SNRは約34 dB |
| `models/decoder-f16.safetensors` | 公式音声デコーダーをFP16で保存したもの。362 MB（`decoder-q8.safetensors` がなければこちらを使います） |

`compact-dit` はDiTの大部分の行列をQ4_0に変換します。`compact-majorana` はテキスト埋め込みとテキストエンコーダーのMLPのダウンプロジェクションを、`../inkling/majorana.h` のv4_200トレリス形式に変換します。トレリスは重みあたり2ビットで、スケールや符号の記録を含めても2.5ビット以下です。公式の重みをそのまま配置して生成することもできます。

```sh
./ace-music compact-dit /path/to/official/dit/weights.safetensors dit-q4.safetensors
./ace-music compact-majorana dit-q4.safetensors models/dit/weights.safetensors
./ace-music compact-decoder /path/to/official/decoder/weights.safetensors models/decoder-f16.safetensors
./ace-music compact-decoder models/decoder-f16.safetensors models/decoder-q8.safetensors 8
```

### 圧縮の測定結果

同じシードと同じ音楽トークンで、潜在表現・波形の差を測りました。

| 変更 | 結果 |
| --- | --- |
| デコーダーをQ8_0 | 波形SNR 約34 dB。195 MB（採用） |
| デコーダーをQ4_0 | 波形SNR 約9.7 dB。実用になりません |
| DiT本体のMLPをMajorana v4_200 | 潜在表現の相対誤差0.50（8ステップと30ステップの差は0.06）。約200 MB減るが音質を損ねるため非採用 |

`compact-majorana` は、既定の対象に加えて、名前の部分文字列（`&` でAND）でテンソルを追加できます（例: `'model.transformer.layers&mlp.'`）。

モデル重みには [ACE Music V1 Flash Community License Agreement](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE) が適用されます。

## 潜在フレームの直接デコード

```sh
./ace-music decode models/decoder-f16.safetensors latents.npy music.wav
```

`latents.npy` はC順序・リトルエンディアンfloat32の128列の行列です。同じデータはヘッダーなしの `.f32` でも渡せます。1フレームは40 msに対応します。出力には新しいファイル名を指定します。
