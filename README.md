# FC東京 観客動員予測（天候なしOLS）

FC東京ホームゲームの入場者数をOLS（最小二乗法）で予測します。
天候データ・Notebook・他のモデルは使用しません。

## 構成

```text
fctokyo_modeling.py       # 前処理・学習・評価・1試合予測
requirements.txt
 tests/                  # 履歴リーク・予測のテスト
 data/raw/J1_tokyo_home_2015-2024.csv
```

元データは2015〜2024年の174試合です。CSVはローカルに保持していますが、
`.gitignore` の `*.csv` によりGitには含まれません。

## 実行

```bash
pip install -r requirements.txt
python fctokyo_modeling.py
python -B -m unittest discover -s tests -v
```

学習は2015〜2023年の152試合（履歴不足の先頭3試合を除外）、
テストは2024年の19試合です。参考値はR² = 0.811、RMSE = 約5,285人です。

## 特徴量

- 対戦相手のダミー変数（同梱CSVの基準チームは京都）
- コロナ禍ダミー（2020・2021年）
- 国立フラグ
- 休日フラグ（土・日・祝。元CSVの試合日表記から判定）
- 直前3ホーム試合の平均入場者数
- 定数項

移動平均は日付順に `shift(1).rolling(3).mean()` で計算します。
対象試合を含めず、シーズンをまたぐ直前のホーム試合を使います。
スコア・K/O時刻・天候は不要です。

## 1試合の予測

```python
from fctokyo_modeling import train_ols, predict_match

metrics, model = train_ols()  # 一度学習してモデルを再利用
attendance = predict_match(
    model,
    opponent="浦和",
    is_holiday=True,
    is_national=False,
    previous_attendances=[25000, 28000, 30000],
    season=2024,
)
print(f"予測入場者数: {attendance:,.0f} 人")
```

`train_ols()` が返すモデルの学習期間はテスト年より前です。
上記は2024年の仮想試合の例で、最新シーズン向けに再学習したモデルではありません。
直前3試合の入場者数は、対象試合の前に完了したFC東京ホーム試合の実績を渡してください。
未知の対戦相手・不正な履歴入力はエラーになります。

現構成は従来の評価との比較のため、同梱CSV全期間から対戦相手の列を定義しています。
学習期間に実績がない相手の独自効果は推定できません。
CSVの対戦相手構成を変える場合は、ダミー変数の基準チームも確認してください。

評価は各試合直前までの実績を利用する方式です。開幕前にシーズン全体を一括予測する
精度ではありません。予測値はOLSの生の値で、会場収容人数による上限処理はしていません。
