# IoT Attack Classification

Классификация атак на IoT-устройства по сетевым потокам. Датасет CIC-BCCC-NRC TabularIoTAttack-2024.

Решаются две задачи: бинарная (attack/benign) и мультикласс (15 классов).

## Стек

Python, pandas, scikit-learn, XGBoost, LightGBM, CatBoost, Optuna, SHAP, imbalanced-learn, MLflow.

## Данные

15 CSV-файлов с сетевыми потоками, 87 колонок: длительность, пакеты, IAT-статистики, TCP-флаги и прочее. Наблюдается сильный дисбаланс классов — от 2.1M строк (DoS TCP Flood) до 70 строк (Recon Ping Sweep).

После feature engineering осталось 63 признака. Добавлены `pkt_ratio`, `flow_asymmetry`, `iat_variability`, `flag_density` и другие. Train/test split выполнен 80/20, stratified.

## Результаты

### Binary классификация

Лучшая модель — XGBoost после Optuna. F1-macro = 0.9918, ROC-AUC = 1.0, inference 0.004 ms/sample. Модель достигает высокой точности разделения атакующего и нормального трафика.

### Multiclass классификация

Лучшая модель — также XGBoost. F1-macro = 0.79. Многочисленные классы (DoS TCP Flood, Recon Port Scan) распознаются с высокой точностью, редкие — существенно хуже:
- Recon Ping Sweep (всего 70 строк) практически не распознаётся
- MQTT DoS Publish Flood классифицируется как другие варианты MQTT

Наиболее частая ошибка — классификация MITM ARP Spoofing как DDoS ICMP Flood (27% примеров). Внутри семейств DoS и DDoS модель недостаточно разделяет варианты по протоколам (TCP, UDP, ICMP).

![Multiclass confusion matrix](output/artifacts/confusion_matrix_mc_normalized.png)

### Стратегии сэмплирования

Были протестированы SMOTE, ADASYN, SMOTE+Tomek, RandomUnderSampling и class_weights на сабсэмпле 200K. На всех трёх топ-моделях лучший результат даёт baseline без ресэмплирования. На больших объёмах данных модель справляется с дисбалансом самостоятельно, а синтетические примеры ухудшают качество.

### Leave-One-Attack-Out (LOAO)

Главный эксперимент проекта. Для каждой из 14 атак обучается бинарный XGBoost без неё и тестируется на исключённой атаке — проверка способности модели обнаружить ранее невиданный тип атаки.

Средняя detection rate — 53%, но результаты существенно различаются по группам:

- Recon: 85% — Port Scan 99.9%, OS Scan 99.5%, Vulnerability Scan 97.9%. Хорошая обобщающая способность.
- MQTT: 68% — Malformed (94%) и Connect Flood (89%) распознаются, Publish Flood (40%) — нет.
- DoS и DDoS: 18–25% — модель не переносит обучение между вариантами по протоколам. Каждая DoS-атака использует свой протокол, распределения признаков существенно различаются.
- MITM: 27% — единственный класс в группе, ограниченный объём данных.

FPR везде около 0.4% — уровень ложных срабатываний на benign трафике низкий.

Вывод: для обнаружения неизвестных Recon-атак модель готова. Для семейств DoS и DDoS требуется иной подход — anomaly detection или объединённая метка "DoS" без деления по протоколам.

![LOAO heatmap](output/artifacts/loao_heatmap.png)

### SHAP-анализ

Для бинарного классификатора наиболее значимые признаки относятся к метрикам timing, packet length и IAT.

![SHAP binary beeswarm](output/artifacts/shap_beeswarm_binary.png)

Per-class SHAP показывает, что для каждой группы атак модель опирается на свой набор признаков.

![SHAP per class](output/artifacts/shap_per_class.png)

### Learning curve

При обучении на 5K строк F1-macro составляет 0.75, на 700K — 0.94. Рост плавный, плато не достигнуто, но предельный вклад новых данных снижается.

![Learning curve](output/artifacts/learning_curve.png)

### Threshold tuning

Оптимальный порог для бинарного классификатора — 0.577 вместо дефолтного 0.5. Смещение порога даёт небольшое увеличение F1 на граничных примерах.

### Feature importance stability

Spearman-корреляция рангов признаков между моделями находится в диапазоне 0.48–0.63, что соответствует средней согласованности. RF демонстрирует большую стабильность между binary и multiclass постановками, чем XGBoost.

![Feature importance compare](output/artifacts/importance_compare.png)

### Inference benchmark

- binary_xgb — 0.004 ms/sample
- mc_rf — 0.014 ms/sample
- binary_rf — 0.019 ms/sample
- mc_xgb — 0.075 ms/sample

Бинарный XGBoost демонстрирует наибольшую пропускную способность и применим для realtime IDS.

## MLflow

Все эксперименты (baselines, стратегии сэмплирования, Optuna-тюнинг, LOAO) залогированы в `output/mlruns/`.

Страница лучшего бинарного run (`binary_xgb_optuna`) — метрики и гиперпараметры:

![MLflow best binary run](output/mlflow_pngs/binary_xgb_optuna.PNG)

Артефакты этого run — confusion matrix, feature importance, ROC/PR-кривые, classification report:

![MLflow best run artifacts](output/mlflow_pngs/binary_xgb_optuna_artifacts.PNG)

Сравнение F1-macro по всем multiclass-экспериментам:

![MLflow multiclass F1 comparison](output/mlflow_pngs/f1_macro_mc.png)
