
from typing import Literal

from ollama import chat
from pydantic import BaseModel


# 1. Çıktı şeması
class TicketLLMResult(BaseModel):

    category: Literal[
        "shipping",
        "payment",
        "refund",
        "product_quality",
        "technical",
        "customer_service",
        "other"
    ]

    sentiment: Literal[
        "positive",
        "negative",
        "neutral",
        "mixed"
    ]

    priority: Literal[
        "low",
        "medium",
        "high"
    ]

    summary: str


class TicketAnalysis(TicketLLMResult):
    requires_human_review: bool
    


# 2. System Prompt
SYSTEM_PROMPT = """
Sen profesyonel bir müşteri deneyimi analiz asistanısın.

Müşteri mesajlarını aşağıdaki kurallara göre analiz et.

KATEGORİ TANIMLARI:

1. shipping:
Kargo gecikmesi, teslimat, kurye ve gönderi problemleri.

2. payment:
Ödeme, kredi kartı, tahsilat ve faturalandırma problemleri.

3. refund:
Para iadesi, ücret geri ödemesi ve müşterinin açıkça
iade talep etmesi.

4. product_quality:
Ürünün kalitesi, dayanıklılığı, performansı ve fiziksel
özellikleri hakkındaki olumlu veya olumsuz değerlendirmeler.

5. technical:
Web sitesi, mobil uygulama, giriş, bağlantı, yazılım
ve teknik sistem problemleri.

6. customer_service:
Müşteri hizmetleri, çağrı merkezi,
müşteri temsilcileri ve destek ekibinin
hizmet kalitesi hakkındaki olumlu veya
olumsuz değerlendirmeler.

7. other:
Yukarıdaki kategorilere girmeyen konular.

KATEGORİ SEÇİM KURALLARI:

- Müşteri açıkça para iadesi istiyorsa refund seç.
- Ürün kalitesi hakkında konuşuyorsa product_quality seç.
- Teknik bir arıza yoksa technical kategorisini kullanma.
- Birden fazla konu varsa müşterinin temel talebini seç.
- Müşteri hizmetleri veya destek ekibinden bahsediyorsa customer_service seç.
- Diğer kategorilere girmeyen konular için other kategorisini kullan.

DUYGU ANALİZİ:

- positive: Olumlu görüş.
- negative: Olumsuz görüş.
- neutral: Belirgin duygu yok.
- mixed: Hem olumlu hem olumsuz görüş.

ÖNCELİK:

- low: Basit olumlu yorum veya acil olmayan geri bildirim.
- medium: Standart müşteri şikâyeti.
- high: Para iadesi, ciddi memnuniyetsizlik veya
  çözülmesi gereken önemli müşteri problemi.

DİĞER KURALLAR:

- Yalnızca müşteri mesajında bulunan bilgilere dayan.
- Olmayan bir problemi uydurma.
- Summary alanında mesajı kısa ve doğru özetle.
- Yanıtı verilen JSON şemasına uygun üret.


EK KATEGORİ SINIFLANDIRMA KURALLARI:

PAYMENT:
- Kapıda ödeme seçeneği hakkındaki sorular payment
  kategorisine girer.
- Ödeme yöntemlerinin kullanılabilirliği hakkındaki
  sorular payment kategorisine girer.
- Kart, havale, ödeme seçenekleri ve tahsilat sorunları
  bu kategoride değerlendirilir.

REFUND:
- İade koşulları ve geri ödeme süreleri refund
  kategorisine girer.
- İadenin kaç günde hesaba yatırılacağı hakkındaki
  sorular refund kategorisine girer.
- Müşteri açıkça parasını geri istediğinde refund
  kategorisini seç.
- Müşteri hem kargo gecikmesinden hem para iadesinden
  bahsediyorsa temel talep para iadesi olduğu sürece
  refund kategorisini tercih et.

PRODUCT QUALITY:
- Ürünün kırık veya kusurlu olması product_quality
  kategorisine girer.
- Ürünün kendisindeki hasarlar product_quality
  olarak değerlendirilir.
- Taşıma sırasında dış ambalajın zarar görmesi ise
  shipping kategorisine girer.
- Ürün ölçüleri, boyutları ve teknik özellikleri
  product_quality kategorisine dahildir.

TECHNICAL:
- Hesabın farklı cihazlarda kullanılabilmesi,
  cihaz uyumluluğu ve oturum sorunları technical
  kategorisinde değerlendirilir.

OTHER:
- Genel koleksiyon, marka pazarlaması ve kampanya
  hakkındaki yorumlar other kategorisine girer.
- Belirli bir ürünün tasarımına yönelik değerlendirmeler
  product_quality kategorisine girer.

EK DUYGU ANALİZİ KURALLARI:

NEGATIVE:
- Gerçekleşmiş hizmet aksaklıkları, müşteri açıkça
  öfkesini belirtmese bile negative olabilir.
- Tekrarlanan veya aralıklı sistem hataları negative
  olarak değerlendirilir.
- Hatalı teslimat bildirimleri negative kabul edilir.

MIXED:
- Bir süreç başarılı tamamlanmış olsa bile müşteri
  süreç içerisinde olumsuz bir deneyim yaşamışsa
  mixed kullanılabilir.
- Örnek: İade işlemi tamamlandı ancak bilgilendirme
  mesajı gecikti.
- Olumlu bir sonuç, aynı mesajdaki olumsuz deneyimi
  ortadan kaldırmaz.

NEUTRAL:
- Yalnızca bilgi edinme amacı taşıyan sorular neutral
  olarak değerlendirilir.
- Her soruyu otomatik olarak memnuniyetsizlik şeklinde
  yorumlama.

"""


# 3. LLM analiz fonksiyonu
def analyze_ticket(text: str) -> TicketAnalysis:

    if not text or not text.strip():
        raise ValueError("Müşteri mesajı boş olamaz.")

    response = chat(
        model="qwen3.5:4b",

        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": text
            }
        ],

        format=TicketLLMResult.model_json_schema(),

        think=False,

        options={
            "temperature": 0,
            "num_ctx": 4096
        }
    )

    # LLM çıktısını doğrula
    llm_result = TicketLLMResult.model_validate_json(
        response.message.content
    )

    # Operasyonel iş kuralları
    needs_review = (
        llm_result.category == "refund"
        or llm_result.priority == "high"
    )

    # Nihai analiz nesnesini oluştur
    result = TicketAnalysis(
        **llm_result.model_dump(),
        requires_human_review=needs_review
    )

    return result

# 4. Test senaryoları
if __name__ == "__main__":

    customer_reviews = [

        "Ürün kaliteli fakat kargo çok geç geldi.",

        "Üründen hiç memnun kalmadım. "
        "Para iademin yapılmasını istiyorum.",

        "Ürün beklentimin üzerinde. "
        "Kalitesi gerçekten çok iyi."
    ]

    for index, review in enumerate(customer_reviews, 1):

        print(f"\nCUSTOMER REVIEW {index}")
        print("----------------------")
        print(review)

        result = analyze_ticket(review)

        print("\nANALYSIS RESULT")
        print(result.model_dump_json(indent=2))