# 推論コードと重みを合わせて147バイト・149バイトのMNIST分類器

[MNIST Lab](../../README.md) · [日本語の実験一覧](../../docs/index.ja.md) · [English](README.md)

各ファイルはNumPyの読み込み、特徴抽出、54バイトの重み、最終判定をすべて含みます。黒地に白い筆跡の28×28画素の画像を `uint8` 配列 `X` として渡すと、変数 `p` に予測した数字が入ります。

| ファイル | 重みの選択に使った訓練画像1万枚 | MNIST公式テスト | 追加のQMNIST |
| --- | ---: | ---: | ---: |
| [mnist147.py](mnist147.py) | 9,520枚正解 | 9,508 / 10,000（95.08%） | 47,147 / 50,000（94.294%） |
| [mnist149.py](mnist149.py) | 9,528枚正解 | 9,521 / 10,000（95.21%） | 47,227 / 50,000（94.454%） |

## Miles Cranmer氏の4条件との照合

[154バイト版](https://x.com/MilesCranmer/status/2137236204248764563)の作者が[自分に課した条件](https://x.com/MilesCranmer/status/2137489204334506114)を確認しました。最初の3つはファイルから直接検証できます。4つ目は学習の経緯に依存します。

| 条件 | 確認結果 |
| --- | --- |
| Pythonのみ | ファイルをそのままPythonでコンパイルし、画像ごとに新しい名前空間を用意して `X` だけを渡しました。 |
| 印字可能なASCIIのみ | 全バイトが32〜126の範囲で、末尾に改行もありません。 |
| importはNumPyのみ | 2本とも `from numpy import*` のみです。外部の重みや専用の推論処理は不要です。 |
| テストセットで重みを調整しない | 今回の探索にはMNISTの訓練セットだけを使いました。最終探索は再現できますが、出発点の公開重みが作られた過程までは独立に検証できていません。 |

## 公開例との差分

[Solstice Emporium氏の147バイト版](https://x.com/SolsticeEm73365/status/2137307196853739661)は、逆フーリエ変換の結果から3×3の範囲を切り出し、1か所につき6個の特徴を使います。今回は[公開されている54バイトの重み](https://github.com/ajanraj/mnist/blob/4ff0f25e05d4c2d169a9d69134235d017bfe0a93/src/mnist/programs/solstice.py)を出発点にしました。各文字の値を11〜20乗し、符号付き64ビット整数の桁あふれを利用して、10クラス分の重みに展開します。

同じ式を使う[ajanraj氏の公開例](https://github.com/ajanraj/mnist/tree/4ff0f25e05d4c2d169a9d69134235d017bfe0a93)とファイル全体を比較すると、違いはいずれも**先頭から42番目の重み1バイト**です。

| ファイル | 比較対象 | 変更箇所 |
| --- | --- | --- |
| 147 B | [printable.py](https://github.com/ajanraj/mnist/blob/4ff0f25e05d4c2d169a9d69134235d017bfe0a93/src/mnist/programs/printable.py) | `z` → `s` |
| 149 B | [add_x.py](https://github.com/ajanraj/mnist/blob/4ff0f25e05d4c2d169a9d69134235d017bfe0a93/src/mnist/programs/add_x.py) | `z` → `9` |

147バイト版は3番目の重みが `@` です。64の11〜20乗はこの整数演算ではすべて0になり、対応する特徴の寄与が消えます。149バイト版は3番目を空白のまま残し、変換前に `+X` で入力画像を加えます。どちらも重み文字列の先頭の空白はデータの一部です。[ajanraj氏のライセンス表示](LICENSE-ajanraj.txt)を同梱しています。

## 追試

訓練セットの先頭5万枚で重みを2か所ずつ変える探索を行い、最終的に3番目と42番目の重みを各式で279通り試しました。訓練セットの末尾1万枚で正解数が最大の組み合わせを選びました。既存の公開モデルについては以前にもテスト結果を確認しています。今回の2本は両方を固定してから公式テストを実行し、両方の結果を掲載しました。

リポジトリ直下で、64ビット版のPythonとNumPyを使って実行します。既存の環境がある場合は下の2行だけで追試できます。

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install numpy==2.0.2
.venv/bin/python -m total_size.standalone.reproduce
.venv/bin/python -m total_size.standalone.verify --extra
```

[reproduce.py](reproduce.py) は公開重みから最終探索を再実行し、ソース全体が一致するかを確認します。[verify.py](verify.py) はソースの長さ・文字範囲・import・ハッシュと、全画像の予測結果を [results.json](../../results.json) に照らして検証します。[データ取得](../../mnist_data.py)と検証のプログラムは採点対象の2本から独立しています。

`--extra` を省くとMNISTのみを採点します。追加のQMNISTはMNISTの復元分にあたる先頭1万枚を除いています。Python 3.12.16・NumPy 2.0.2とPython 3.11.18・NumPy 2.4.6の両環境で、MNISTの全予測が一致しました。いずれもローカルでの測定値です。[データ不要の実行例](README.md#reproduce-the-results)もあります。
