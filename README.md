# FC東京ホームゲーム入場者数予測API

FC東京のホームゲームを対象に、過去の入場者数と試合条件から入場者数を予測するFastAPIアプリケーションです。予測モデルにはOLS（最小二乗法）を使用し、天候データは利用しません。

アプリケーション起動時に`data/raw/J1_tokyo_home_2015-2024.csv`を読み込み、2015〜2023年のデータで学習します。2024年はホールドアウト評価に使用します。

## 構成

```text
main.py                    # FastAPIアプリケーションとPOST /predict
fctokyo_modeling.py        # 前処理、特徴量作成、OLS学習、評価、予測
requirements.txt           # モデル実行に必要なPythonパッケージ
tests/                     # 履歴特徴量と予測入力のテスト
predict.ipynb              # 予測・分析用Notebook
data/raw/                  # 入力CSV（ローカルデータ）
```

CSVは`.gitignore`の`*.csv`でGit管理対象外です。新しい環境で実行する場合は、同じパスに`J1_tokyo_home_2015-2024.csv`を用意してください。

## セットアップ

Python 3.10以降を想定しています。

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
pip install fastapi uvicorn
```

`requirements.txt`にはモデル実行用の`numpy`、`pandas`、`scikit-learn`、`statsmodels`が定義されています。APIを起動する場合は`fastapi`と`uvicorn`も必要です。

## APIの起動

```bash
uvicorn main:app --reload
```

起動後、Swagger UI（<http://127.0.0.1:8000/docs>）またはOpenAPI JSON（<http://127.0.0.1:8000/openapi.json>）を利用できます。

## 予測リクエスト

`POST /predict`に、対戦相手、休日・国立競技場フラグ、直前3ホーム試合の入場者数、シーズンをJSONで渡します。

```bash
curl -X POST http://127.0.0.1:8000/predict \\
  -H 'Content-Type: application/json' \\
  -d '{
    "opponent": "浦和",
    "is_holiday": true,
    "is_national": false,
    "previous_attendances": [25000, 28000, 30000],
    "season": 2024
  }'
```

レスポンス例:

```json
{
  "predicted_attendance": 28642
}
```

`previous_attendances`には、対象試合より前に行われたFC東京ホーム試合の入場者数を古い順に3件指定してください。件数が3件でない場合、負数・`NaN`を含む場合、学習時に認識されていない対戦相手を指定した場合はエラーになります。

## モデルの特徴量

- 対戦相手のダミー変数（基準チームは京都）
- コロナ禍ダミー（2020・2021年）
- 国立競技場フラグ
- 土日祝フラグ（元データの試合日表記から判定）
- 直前3ホーム試合の平均入場者数
- 定数項

移動平均は日付順に`shift(1).rolling(3).mean()`で計算します。対象試合自身や未来の試合の結果は含めず、シーズンをまたいで直前のホーム試合を使用します。スコア、キックオフ時刻、天候は使用しません。

## コマンドラインでの学習・評価

```bash
python fctokyo_modeling.py
```

2015〜2023年を学習データ、2024年をテストデータとして、R²とRMSEを表示します。評価値はデータや環境により変わるため、固定の性能保証値ではありません。

## テスト

```bash
python -B -m unittest discover -s tests -v
```

テストでは、履歴特徴量が未来の入場者数に影響されないこと、学習・テスト期間の分割、予測値の整合性、不正な入力の拒否、天候特徴量を使用していないことを確認します。

## Pythonから直接利用する場合

```python
from fctokyo_modeling import predict_match, train_ols

metrics, model = train_ols()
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

`train_ols()`は、モデルと2024年ホールドアウトの`ModelResult`を返します。予測値はOLSの生の出力であり、会場の収容人数による上限処理は行いません。
