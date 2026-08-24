# Alzheimer's Stage Classification from MRI (Transfer Learning with VGG16)

طبقه‌بندی مراحل آلزایمر (بدون زوال عقل / خفیف خیلی کم / خفیف / متوسط) از روی تصاویر MRI مغز، با استفاده از Transfer Learning روی معماری VGG16.

## ⚠️ توجه مهم

این پروژه یک **تمرین پژوهشی/آموزشی** روی داده‌ی عمومی است، نه یک ابزار تشخیص بالینی. تشخیص واقعی آلزایمر نیازمند ارزیابی جامع بالینی توسط متخصص است، نه فقط یک اسکن.

## دیتاست

[OASIS Alzheimer's Detection](https://www.kaggle.com/datasets/ninadaithal/imagesoasis) — حدود ۸۶,۰۰۰ تصویر MRI برش‌خورده‌ی مغز، در ۴ کلاس (Non Demented, Very Mild Dementia, Mild Dementia, Moderate Dementia). این دیتاست به‌مراتب بزرگ‌تر از ABIDE است و چون تصاویر واقعی مغز هستند (نه ماتریس همبستگی انتزاعی)، Transfer Learning با وزن‌های ImageNet منطقی و مفید است.

## چرا VGG16 با Transfer Learning این‌بار منطقی است

برخلاف پروژه‌ی قبلی (طبقه‌بندی روی ماتریس اتصال fMRI که شباهتی به تصویر واقعی نداشت)، اینجا با عکس‌های واقعی سروکار داریم. لایه‌های اولیه‌ی VGG16 که روی میلیون‌ها عکس ImageNet آموزش دیده‌اند، لبه‌ها، بافت‌ها و الگوهای بصری عمومی را تشخیص می‌دهند — این ویژگی‌ها برای هر نوع تصویر (از جمله MRI) مفیدند. به همین دلیل:

1. ابتدا فقط لایه‌های جدید (classifier head) را آموزش می‌دهیم، لایه‌های VGG16 منجمدند.
2. سپس چند لایه‌ی آخر VGG16 را هم باز می‌کنیم و با نرخ یادگیری بسیار کوچک fine-tune می‌کنیم (تا دانش عمومی خراب نشود).

## پیش‌نیاز: احراز هویت Kaggle

۱. یک حساب در kaggle.com بساز.
۲. برو به Settings → API → Create New Token (فایل `kaggle.json` دانلود می‌شود).
۳. این فایل را در مسیر `~/.kaggle/kaggle.json` قرار بده (یا در Colab، با `files.upload()` آپلودش کن و بعد `!mkdir -p ~/.kaggle && cp kaggle.json ~/.kaggle/` را اجرا کن).

## نحوه اجرا

```bash
pip install tensorflow scikit-learn matplotlib numpy kagglehub
python alzheimer_vgg16_classification.py
```

توصیه می‌شود روی Google Colab با GPU اجرا شود — هم دانلود دیتاست هم آموزش VGG16 روی ۸۶ هزار تصویر روی CPU بسیار کند خواهد بود.

## خروجی‌ها

- `training_curves.png` — روند دقت و loss در دو مرحله‌ی آموزش (استخراج ویژگی + fine-tuning)
- `confusion_matrix.png` — ماتریس درهم‌ریختگی روی داده‌ی تست
- گزارش کامل طبقه‌بندی (`classification_report`) در خروجی ترمینال

## محدودیت‌های شناخته‌شده

کلاس‌ها در این دیتاست نامتوازن‌اند (نمونه‌های "Moderate Dementia" کم‌تر از بقیه است)؛ تصاویر دو‌بعدی از یک برش مغز هستند، نه حجم سه‌بعدی کامل؛ و دقت بالا در این نوع دیتاست‌های آماده‌شده گاهی به دلیل شباهت زیاد بین تصاویر یک بیمار (data leakage بین train/test) بیش از واقعیت گزارش می‌شود — نتایج را با احتیاط تفسیر کن.
