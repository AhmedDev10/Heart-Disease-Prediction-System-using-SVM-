

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score


def load_data(path="heart.csv"):
    """قراءة الملف وإرجاع DataFrame"""
    try:
        df = pd.read_csv(path)
        print(f"✅ تم تحميل البيانات بنجاح: {df.shape}")
        return df
    except FileNotFoundError:
        print(f"❌ ملف {path} غير موجود")
        return None


def preprocess(df):
    """
    1) تحويل المتغيرات الفئوية إلى مؤشرات (one-hot)
    2) فصل X و y
    """
    if df is None:
        return None, None

    df = df.copy()

    # التحقق من القيم المفقودة
    if df.isnull().sum().any():
        print("⚠️  يوجد قيم مفقودة، سيتم حذفها")
        df = df.dropna()

    # التحقق من العمود الهدف
    if "HeartDisease" not in df.columns:
        raise ValueError("❌ لم أجد عمود 'HeartDisease' في البيانات.")

    # تحويل الأعمدة النصية إلى dummy variables
    df_encoded = pd.get_dummies(df, drop_first=True)

    # فصل الخصائص والهدف
    X = df_encoded.drop("HeartDisease", axis=1)
    y = df_encoded["HeartDisease"].astype(int)

    print(f"✅ بعد المعالجة: X shape {X.shape}, y shape {y.shape}")
    return X, y


def split_and_scale(X, y, test_size=0.2, random_state=42):
    """تقسيم البيانات ثم تطبيق StandardScaler"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"✅ تم تقسيم البيانات: التدريب {X_train_scaled.shape}, الاختبار {X_test_scaled.shape}")
    return X_train_scaled, X_test_scaled, y_train, y_test


def train_and_evaluate(X_train, X_test, y_train, y_test, kernel="linear", C=1.0):
    """تدريب SVM وتقييمه"""
    model = SVC(kernel=kernel, C=C, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print("\n" + "=" * 50)
    print("🎯 نتائج نموذج SVM")
    print("=" * 50)
    print(f"📊 Kernel = {kernel}, C = {C}")
    print("\n🔢 Confusion Matrix:")
    print(cm)
    print(f"\n✅ الدقة (Accuracy): {acc:.4f}")
    print("\n📈 Classification Report:")
    print(report)
    print("=" * 50)

    return model, cm, acc, report


def main():
    try:
        print("🚀 بدء تشغيل نموذج SVM للتنبؤ بأمراض القلب...")

        # 1. تحميل البيانات
        df = load_data("heart.csv")
        if df is None:
            return

        # 2. استكشاف البيانات
        print("\n📋 استكشاف البيانات:")
        print(f"   - الشكل: {df.shape}")
        print(f"   - الأعمدة: {df.columns.tolist()}")
        print(f"   - أول 3 صفوف:")
        print(df.head(3))

        # 3. معالجة البيانات
        X, y = preprocess(df)
        if X is None:
            return

        # 4. تقسيم وتقييس البيانات
        X_train, X_test, y_train, y_test = split_and_scale(X, y)

        # 5. التدريب والتقييم
        model, cm, acc, report = train_and_evaluate(
            X_train, X_test, y_train, y_test,
            kernel="linear", C=1.0
        )

        print("\n🎉 تم الانتهاء بنجاح!")
        return model

    except Exception as e:
        print(f"❌ حدث خطأ: {e}")
        return None


# اختبار نماذج مختلفة
def test_different_models():
    """اختبار نماذج SVM بإعدادات مختلفة"""
    try:
        print("\n" + "=" * 60)
        print("🧪 اختبار نماذج SVM بإعدادات مختلفة")
        print("=" * 60)

        # تحميل البيانات
        df = load_data("heart.csv")
        if df is None:
            return

        X, y = preprocess(df)
        if X is None:
            return

        X_train, X_test, y_train, y_test = split_and_scale(X, y)

        # قائمة بالإعدادات المختلفة
        configurations = [
            {"kernel": "linear", "C": 1.0},
            {"kernel": "rbf", "C": 1.0},
            {"kernel": "poly", "C": 1.0},
            {"kernel": "linear", "C": 0.1},
            {"kernel": "linear", "C": 10.0}
        ]

        best_acc = 0
        best_model = None

        for config in configurations:
            print(f"\n🔍 تجربة: kernel={config['kernel']}, C={config['C']}")
            model, cm, acc, report = train_and_evaluate(
                X_train, X_test, y_train, y_test,
                kernel=config['kernel'], C=config['C']
            )

            if acc > best_acc:
                best_acc = acc
                best_model = model
                print(f"⭐ أفضل دقة حتى الآن: {best_acc:.4f}")

        print(f"\n🏆 أفضل دقة تم تحقيقها: {best_acc:.4f}")
        return best_model

    except Exception as e:
        print(f"❌ حدث خطأ في اختبار النماذج: {e}")
        return None


if __name__ == "__main__":
    # تشغيل النموذج الأساسي
    model = main()
