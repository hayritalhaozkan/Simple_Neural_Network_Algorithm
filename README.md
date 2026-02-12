# Sıfırdan Basit Yapay Sinir Ağı/ Simple Neural Network from Scratch


## [TR]
Bu proje, herhangi bir yüksek seviyeli makine öğrenmesi kütüphanesi (TensorFlow, PyTorch veya Scikit-learn gibi) kullanmadan, sadece **NumPy** kullanılarak sıfırdan inşa edilmiş bir **Yapay Sinir Ağı (YSA)** modelidir. Temel amaç, ileri yayılım (forward propagation) ve geriye yayılım (backpropagation) süreçlerinin arkasındaki matematiksel mantığı modellemektir.

### Özellikler
* **Mimari:** 2 Giriş düğümü, 1 Gizli katman (2 nöron) ve 1 Çıkış katmanı.
* **Aktivasyon Fonksiyonu:** Hem gizli hem de çıkış katmanlarında Sigmoid fonksiyonu.
* **Optimizasyon:** Manuel türev hesaplamalarıyla Gradyan İnişi (Gradient Descent).
* **Kayıp Fonksiyonu:** Ortalama Kare Hata (MSE).
* **Görev:** İkili sınıflandırma (Boy/Kilo verilerine göre cinsiyet tahmini).

### Kullanılan Matematik
Ağ, ağırlıklarını **Zincir Kuralı** kullanarak günceller:
$$\frac{\partial Loss}{\partial w} = \frac{\partial Loss}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial z} \cdot \frac{\partial z}{\partial w}$$

---

## [EN]
This project demonstrates a basic **Artificial Neural Network (ANN)** built entirely from scratch using only the **NumPy** library. No high-level machine learning frameworks (like TensorFlow, PyTorch, or Scikit-learn) were used. The goal is to model the fundamental mathematical logic behind forward propagation and backpropagation.

### Features
* **Architecture:** 2 Input nodes, 1 Hidden layer (2 neurons), and 1 Output layer.
* **Activation Function:** Sigmoid function for both hidden and output layers.
* **Optimization:** Gradient Descent with manual derivative calculations.
* **Loss Function:** Mean Squared Error (MSE).
* **Task:** Binary classification (Gender prediction based on height/weight metrics).

### Mathematics Involved
The network updates its weights using the **Chain Rule**:
$$\frac{\partial Loss}{\partial w} = \frac{\partial Loss}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial z} \cdot \frac{\partial z}{\partial w}$$

---

## 🚀 How to Run / Nasıl Çalıştırılır

1. **Clone the repository / Repoyu kopyalayın:**
   ```bash
   git clone [https://github.com/hayritalhaozkan/Simple_Neural_Network_Algorithm.git](https://github.com/hayritalhaozkan/Simple_Neural_Network_Algorithm.git)

2. **Install dependencies / Bağımlılıkları yükleyin:**
    ```bash
    pip install numpy

3. **Run the script / Betiği çalıştırın:**
    ```bash
    python network.py    