# FD001 — self-attention sonrası son zaman konumu

Mimari: CNN16→16→16(kernel5/3/3) →2başlıklı self-attention →residual+LayerNorm →sonzaman konumu →Dense16 →ReLU →Dropout0,2 →Linear1.

Yalnız Flatten640yerine sonkonum16 ve buna bağlıDensegirdisi değişti. Parametre14.097→4.113. Kaynak eğitim/selection/run ASTkarşılaştırmaları aynı. 150içeğitim+25refit tamamlandı,175checkpoint yeniden doğrulandı. Son çalışma **FD001** ile yapıldı.

DışRMSE14,484±0,198;MAE10,877±0,159. Self-attention+Flatten referansı14,894±0,489/11,733±0,588. Yeni dışRMSE5tohumun4ünde daha düşük; ortalamafark−0,409. DüzCNN+Flatten14,035RMSEile daha düşük.

İçtrain11,850,validation14,731,gap2,881;best-to-last artış0,742. Seçilen75içeğitimin tamamı erken durdu;69/75geçaşırıöğrenme göstergesi. Refit10–22epoch;25/25LRseçimi0,003. 0,0001adaylarından50içeğitim100epoch sınırına ulaştı; seçilen adayların hiçbirinde bu sınıra ulaşılmadı.

Referansa göre içgapazalsa da içvalidation yükseldiği için tekbaşına overfittingiyileşmesi denmez. Dışbaşarı iyileşti, fakat başlıkkapasitesi ve rastgele başlatmaların şekli de değişti; sonuç yalnız tek bir nedene bağlanamaz.

[Ortak karşılaştırma ve grafikler](cnn_attention_comparison.md) · [Kaynak](../../experiments/fd001/cnn_self_attention_last/) · [Sonuçlar](../../results/fd001/cnn_self_attention_last/) · [Notebook](../../notebooks/fd001/cnn_attention_results.ipynb)
