# 多種Lotka–Volterra：GVAR実験の再現とGSE-VARの比較

GVAR原論文の第4.2節・付録H.3/Kの捕食者・被食者実験を再現する。
GVAR、線形VAR、Bernoulliゲート・期待L0正則化・DisARMを用いるGSE-VARを比較する。

## リモートでの実行

CUDA対応PyTorchが使えるPython環境で、リポジトリのルートから実行する。
`bundle`で生成したZIPを使う場合は、展開先をリポジトリのルートとして扱う。
長時間のリモート実行はtmux内で行う。仮想環境を有効化した端末でインストールし、
使用可能なGPUを指定して起動する。次はGPU0・1を使う例である。

```bash
python -m pip install -e ".[experiments]"
tmux new-session -s lotka -c "$PWD" "'$(command -v python)' -u -m experiments.lotka_volterra.run --devices cuda:0 cuda:1 --offline; exec bash"
```

起動元のPythonの絶対パスを渡すため、tmuxサーバーの仮想環境設定に依存しない。
`Ctrl+B`を押してから`D`で離脱し、`tmux attach -t lotka`で戻る。
使用可能なGPUごとに独立したワーカーが、次の学習候補を共通キューから取得する。
1枚のGPUにつき1プロセスとし、線形VARの計算は各ワーカーのCPUで行う。
GPU番号はその環境のPyTorchから見える番号で指定する。
`CUDA_VISIBLE_DEVICES=2,4,5`なら指定は`cuda:0 cuda:1 cuda:2`になる。
1枚だけで実行する場合は`--devices cuda:0`とする。

初回は著者の固定コミットからCSVを取得し、SHA-256を検証する。
入力データを含むZIPを使う場合、ネットワークアクセスを禁止して実行できる。
候補数と設定は次のコマンドで確認できる。

```bash
python -m experiments.lotka_volterra.run plan
```

本実験の前に、同じ入出力・候補探索・集計を短時間で確認できる。

```bash
python -m experiments.lotka_volterra.run --mode smoke --devices cpu cpu --offline
```

通常の出力先は`results/14_LotkaVolterra/full_<識別子>/`。
同じソース、設定、ライブラリバージョンなら同じ出力先になる。
中断後は同じコマンドを再実行すると、完了した候補をチェックサム検証して再利用する。
未完了の学習は最初から実行する。失敗した候補は`failure.json`を確認し、
原因を解決してから`--retry-failed`で再実行する。
プロセスを強制終了した場合は、`RUNNING.lock`に記録されたホスト・PIDの停止を
確認してから、そのロックファイルを削除する。

## 完了済みの探索・本評価を引き継ぐ

別のプロジェクトまたは実行ディレクトリを`--reuse-from`で指定すると、
同じ設定・系列・学習seedの完了済み結果をコピーする。完了した予備探索も引き継ぎ、
その平均符号BAで選んだ1設定だけを本評価する。GVARは順方向・逆方向の片方だけが
完了している場合も、その学習済みキャッシュを利用する。
未完了の候補は実行キューに入り、完了した候補と合わせて集計される。
提案手法を新しく学習し、線形VAR・GVARだけを引き継ぐ場合は
`--reuse-baselines-from`を用いる。

転送したZIPを既存プロジェクトの隣に展開する例を示す。
既存の実行は、そのtmuxセッション内で`Ctrl+C`を押して終了し、
`Ctrl+B`、`D`で離脱してから切り替える。

```bash
cd /data/zemi/kurita/GSE-VAR
python -m zipfile -e lotka_volterra_selected.zip lotka_volterra_selected
cd lotka_volterra_selected
tmux new-session -s lotka-selected -c "$PWD" "'$(command -v python)' -u -m experiments.lotka_volterra.run --devices cuda:0 cuda:1 --offline --reuse-from ..; exec bash"
```

仮想環境を有効にした端末で実行する。依存ライブラリは既存実験と共通である。
再利用元には、実行ディレクトリ、プロジェクト、複数のプロジェクトを置いた親フォルダを指定できる。
条件が一致する実行のうち最も新しく起動されたものを選び、実際のパスを表示する。
上の例は既存プロジェクトを親フォルダから検索する。実行ディレクトリを直接指定すると
再利用元を固定できる。以降の再開にも同じコマンドを用いる。

再利用前に入力配列のSHA-256、ライブラリのバージョン、比較手法の設定と
学習・評価処理を照合する。出力配列のチェックサムも検証し、コピー元の結果を保持する。
記録は`reuse_results.json`（比較手法だけの場合は`reuse_baselines.json`）に保存する。
各学習の途中チェックポイントからの再開は行わず、
完了した学習単位で引き継ぐ。

## 転送用ZIPとNotebook

```bash
python -m experiments.lotka_volterra.run bundle --offline
```

`results/14_LotkaVolterra/lotka_volterra_selected.zip`に、実装、実験コード、
依存定義、検証済み公開CSV、生成済み予備系列をまとめる。
`BUNDLE_MANIFEST.json`には収録ファイルのSHA-256を保存する。
既存の学習結果、論文、ポスターは収録しない。

Notebookは`experiment.ipynb`。`TRAIN=True`で同じランナーを起動する。
`DEVICES`でGPU、`REUSE_FROM`で再利用元を指定できる。
CLIとNotebookは同じ設定と実装を使用する。

## データと原論文の条件

| 項目 | 条件 |
|---|---|
| 観測変数 | 被食者10種＋捕食者10種、計20変数 |
| 観測数 | 2,000時点、独立5系列 |
| 最大ラグ | 全手法とも1 |
| 相互作用 | 各種に異種の親2種、自己辺を除く真辺40本 |
| 方程式 | α=ρ=1.1、β=δ=0.2、η=2.75×10⁻⁵ |
| 数値積分 | 著者のRK4、刻み0.01、20,000ステップから10点おきに採用 |
| ノイズ・初期値 | 各積分ステップに正規ノイズSD0.1、初期個体数U(10,100)、負値を0に丸める |
| 公開データの生成seed | 42〜46 |
| 前処理 | 著者が公開した全系列標準化済みCSVをそのまま使用 |
| 評価対象 | 行=予測先、列=入力元。自己辺を除外 |

本評価には著者公開の5系列を使用し、ダウンロード元と10ファイルのハッシュを
`source_manifest.json`に固定する。再シミュレーションの丸め誤差が本評価に入らない。
予備系列は同じ著者生成器にseed10000〜10002を与えて作る。
公開データと生成器の一致はテストで検証する。

## 学習と設定選択

GVARは2隠れ層・各50ユニット、Adam、学習率0.0001、500エポック、バッチ256。
λ=`[0,0.25,0.5,0.75,1]`、γ=`[0,0.0025,0.005,0.0075,0.01]`の25候補を調べる。
候補(i,j)の学習seedは著者と同じ`42+i+j`で、5系列と順方向・逆方向で共通にする。
GVARのモデル、エポック処理、TRGCの20分位点・退化解の扱いを著者実装に合わせる。
線形VARは著者の`LinVAR`を用い、statsmodelsのVAR(1)、定数項、F検定、
全400組を対象とするBH補正（FDR0.05）で構造を求める。

GSE-VARの係数生成器は中間層1層・32ノード、10,000エポック、
係数／ゲート学習率0.003／0.03、係数L2重み0.001、初期ゲート確率0.5。
期待L0のスケール`[0.003,0.01,0.03,0.1,0.2]`と平滑化係数`[0.01,0.1]`を組み合わせる。
λ₀=scale/(K×20×20)とし、10設定×3独立予備系列の計30回を学習する。
係数生成器とゲートをDisARM＋Adamで同時更新する。

比較表では、独立した3予備系列の平均符号BAが最大の設定をGVARとGSE-VARで
それぞれ1つ選び、公開5系列に共通に適用する。同点時は辺数、中間層のノード数、設定ハッシュの順で決める。
GSE-VARの予備系列の学習seedは142、本評価は42〜46。
線形VARの検定設定は固定する。

本評価はGVARとGSE-VARで各1設定、線形VARは固定設定を使用する。
予備探索は105ジョブ（GSE-VAR 30 fit、GVAR 150 fit）、
本評価は15ジョブ（GSE-VAR 5 fit、GVAR 10 fit、線形VAR 5 fit）となる。
GVARは1ジョブで順・逆方向を各1回学習する。予備探索が完了していれば、
残る本評価は最大20 fitであり、完了済みの本評価も引き継ぐ。

## 指標と出力

- `summary.csv`：独立予備系列で選んだ3手法の平均と母標準偏差（ddof=0）。
- `main_metrics.csv`：選択済み設定における各5系列の結果。
- `main_all_candidates.csv`：各手法の採用設定における各5系列の結果。
- `gvar_selected_setting.json`：独立予備系列で選んだGVARの設定と本評価の平均・標準偏差。
- `paper_table3_comparison.csv`：GVARと線形VARの論文Table 3との数値差。設定選択方法も記録する。
- `figures/`：正負のBA、符号付き構造、係数時系列のPDF/PNG。
- `jobs/<ID>/`：設定、指標、予測、係数、ゲート、確率、重み、全エポックの履歴、チェックポイント。
- `manifest.json`、`source_snapshot.json`、`inputs.json`：設定、ソース、実行環境、入力ハッシュ。
- `worker_*.log`、`worker_*_environment.json`：ワーカーの進捗とGPU情報。

主指標はBA_pos、BA_negとその平均。符号は時間方向の係数の中央値で決め、
選択されなかった辺を0にする。グラフのBA、F1、AUROC、AUPRCも保存する。
著者のコードでAUPRCと呼ぶ指標はAverage Precisionなので、`auprc`にはAPを保存し、
台形積分は`auprc_trapezoid`として分ける。
ランキング用スコアはGVARが係数絶対値の時間中央値、線形VARがBH補正済みp値の負値、
GSE-VARが選択済み設定のゲート確率。本評価の正解を使ったλ₀の再選択は行わない。

集計・図の再生成には学習は不要。

```bash
python -m experiments.lotka_volterra.run aggregate --study results/14_LotkaVolterra/full_<ID>
```

## 原典との差を追跡する箇所

固定コミットの`bin/run_grid_search.py`にはLotka–Volterraのλ範囲0〜3という記述があるが、
論文Table 8/Figure 9と保存済み`bin/logs/LotkaVolterra/gvar/lambdas.csv`は0〜1。
本実験は論文と保存済みログの0〜1を採用する。
エポック処理は著者コードの平滑化計算とバッチ処理を維持する。
本実験では独立予備系列で設定を選び、その設定を本評価の5系列に適用する。
論文Table 3との差は`paper_table3_comparison.csv`に保存する。

## 出典

- [GVAR論文](https://arxiv.org/abs/2101.07600)：§4.2、Table 3、Appendix H.3/K。
- [固定した著者リポジトリ](https://github.com/i6092467/GVAR/tree/e06268f87fbe923580af14b2cab26399191747a6)。
- [公開データ](https://github.com/i6092467/GVAR/tree/e06268f87fbe923580af14b2cab26399191747a6/datasets/experiment_data/lotka-volterra)。
- [保存済みGVARグリッド](https://github.com/i6092467/GVAR/tree/e06268f87fbe923580af14b2cab26399191747a6/bin/logs/LotkaVolterra/gvar)。
