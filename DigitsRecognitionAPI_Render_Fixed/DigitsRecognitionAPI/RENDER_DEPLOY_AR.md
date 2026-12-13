# نشر المشروع على Render (شرح عربي)

## بنية GitHub الحالية

إذا كان المستودع يحتوي على مجلد `DigitsRecognitionAPI` وفي داخله ملف `Dockerfile` وبقية ملفات المشروع، اضبط إعدادات خدمة Render كالتالي:

- **Root Directory:** `DigitsRecognitionAPI`
- **Runtime:** Docker
- **Dockerfile Path:** `Dockerfile`
- **Docker Build Context Directory:** `.` (إذا ظهر هذا الخيار)
- **Health Check Path:** `/live` (اختياري)

إذا كان Render مضبوطاً على جذر المستودع بدلاً من المجلد الفرعي، فلن يجد ملف Dockerfile. لا تضع `DigitsRecognitionAPI/DigitsRecognitionAPI`؛ استخدم الاسم مرة واحدة فقط.

## متغيرات البيئة

في Render > Environment أضف:

- `APP_ENV` = `production`
- `API_KEY` = مفتاح عشوائي طويل لا يقل عن 32 حرفاً
- `INFERENCE_BACKEND` = `torch`
- `MODEL_PATH` = `models/best_model.pt`

لا تضع مفتاح API الحقيقي في GitHub أو في ملفات عامة. لا تستخدم القيمة التجريبية الموجودة في `.env.example`.

## تنبيه بخصوص جاهزية التعرف

نسخة المصدر لا تحتوي على checkpoint مدرّب `models/best_model.pt`. لذلك قد ينجح بناء Docker ويبدأ الخادم، لكن `/health` سيعيد `503 model_not_ready` وسيعيد مسار التعرف `503` إلى أن يتم تدريب النموذج ووضع checkpoint الصحيح في `models/`.

لا تعتبر النموذج جاهزاً للإنتاج بمجرد نجاح البناء. يجب تدريب النموذج على بيانات تمثل صورك فعلياً ثم قياس دقة السلسلة الكاملة على مجموعة اختبار مستقلة.

## ملاحظة خطة Render المجانية

الخدمة المجانية قد تدخل في وضع النوم عند عدم الاستخدام؛ هذا لا يحقق شرط التشغيل المستمر دون نوم.
