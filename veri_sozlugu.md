# Veri sözlüğü (Base.csv)

1.000.000 satır, 32 sütun. Aralıklar dosyadan ölçülmüş, açıklamalar veri setinin belgesinden (datasheet) çevrilmiştir. "−1 = eksik" yazan sütunlarda negatif değerler NaN'a çevrilir.

## Hedef

| Sütun | Açıklama |
|---|---|
| `fraud_bool` | 1 = dolandırıcılık (11.029 satır, %1,10), 0 = meşru |

## Sayısal

| Sütun | Aralık | Açıklama |
|---|---|---|
| `income` | 0,1 – 0,9 | Yıllık gelir (ondalık dilim) |
| `name_email_similarity` | 0 – 1 | Ad ile e-posta adresinin benzerliği |
| `prev_address_months_count` | −1 – 383 | Önceki adreste geçen ay (−1 = eksik) |
| `current_address_months_count` | −1 – 428 | Şimdiki adreste geçen ay (−1 = eksik) |
| `customer_age` | 10 – 90 | Yaş, onluğa yuvarlanmış. **Hassas öznitelik** |
| `days_since_request` | 0 – 78,5 | Başvurudan bu yana geçen gün |
| `intended_balcon_amount` | −15,5 – 113 | Başvuruda aktarılan ilk tutar (negatif = eksik) |
| `zip_count_4w` | 1 – 6.700 | Aynı posta kodundan son 4 haftadaki başvuru |
| `velocity_6h` | −171 – 16.716 | Son 6 saatte saatlik ortalama başvuru (negatif değer eksik sayılmaz) |
| `velocity_24h` | 1.300 – 9.507 | Son 24 saatte saatlik ortalama başvuru |
| `velocity_4w` | 2.826 – 6.995 | Son 4 haftada saatlik ortalama başvuru |
| `bank_branch_count_8w` | 0 – 2.385 | Seçilen şubeye son 8 haftadaki başvuru |
| `date_of_birth_distinct_emails_4w` | 0 – 39 | Aynı doğum tarihli başvuranların son 4 haftadaki e-posta sayısı |
| `credit_risk_score` | −170 – 389 | Bankanın iç risk puanı (negatif değer eksik sayılmaz) |
| `bank_months_count` | −1 – 32 | Varsa önceki hesabın yaşı, ay (−1 = eksik) |
| `proposed_credit_limit` | 190 – 2.100 | Önerilen kredi limiti |
| `session_length_in_minutes` | −1 – 85,9 | Oturum süresi, dakika (−1 = eksik) |
| `device_distinct_emails_8w` | −1 – 2 | Cihazdan son 8 haftada kullanılan farklı e-posta (−1 = eksik) |
| `device_fraud_count` | 0 | Cihazla yapılmış dolandırıcılık. Base'de hep 0, **kullanılmaz** |

## Kategorik

| Sütun | Düzey sayısı | Açıklama |
|---|---|---|
| `payment_type` | 5 | Ödeme planı (anonim: AA–AE) |
| `employment_status` | 7 | İstihdam durumu (anonim: CA–CG). **Hassas öznitelik** |
| `housing_status` | 7 | Konut durumu (anonim: BA–BG) |
| `source` | 2 | Başvuru kanalı: INTERNET ya da TELEAPP |
| `device_os` | 5 | İşletim sistemi: windows, macintosh, linux, x11, other |

## İkili

| Sütun | Açıklama |
|---|---|
| `email_is_free` | Ücretsiz e-posta sağlayıcısı |
| `phone_home_valid` | Ev telefonu geçerli |
| `phone_mobile_valid` | Cep telefonu geçerli |
| `has_other_cards` | Aynı bankada başka kartı var |
| `foreign_request` | Başvuru bankanın ülkesi dışından |
| `keep_alive_session` | Oturumu açık tutma seçeneği |

## Zaman

| Sütun | Açıklama |
|---|---|
| `month` | Başvuru ayı, 0–7. Model girdisi değildir; yalnızca zamana dayanıklılık kontrolünde kullanılır |

## Türetilen öznitelikler

| Sütun | Tanım |
|---|---|
| `log_days_since_request` | log(1 + `days_since_request`) |
| `hiz_orani` | `velocity_6h` / `velocity_4w` |
| `zayif_iletisim` | Ücretsiz e-posta + geçersiz ev telefonu + geçersiz cep telefonu (0–3) |
