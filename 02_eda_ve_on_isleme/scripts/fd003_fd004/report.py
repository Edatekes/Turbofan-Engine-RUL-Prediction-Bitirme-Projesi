"""Readable EDA tables, raw integrity audit and a read-only results notebook."""
import os,argparse,json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from notebook_io import publish_notebook, add_rebuild_option

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
os.environ['MPLBACKEND']='Agg';os.environ.setdefault('MPLCONFIGDIR','/tmp/fd34-mpl')
from fd003_fd004.pipeline import *
from data_loader import COLUMN_NAMES
import matplotlib.pyplot as plt
import nbformat


def md(df):
    def fmt(v):
        if pd.isna(v):return '—'
        if isinstance(v,(float,np.floating)):return f'{v:.2e}' if v!=0 and (abs(v)<.001 or abs(v)>=1e5) else f'{v:.3f}'
        return str(v)
    labels={'split':'Bölüm','count':'Motor sayısı','min':'En kısa','median':'Medyan','mean':'Ortalama','max':'En uzun','condition':'Koşul','rows':'Kayıt sayısı','fraction':'Oran','engines':'Motor sayısı','unit_number':'Motor','observed_cycles':'Gözlenen çevrim','motors':'Motor sayısı','min_conditions':'En az koşul','max_conditions':'En çok koşul','mean_transition_rate':'Ortalama geçiş oranı','min_transitions':'En az geçiş','max_transitions':'En çok geçiş','sensor':'Sensör','mean_shift_over_train_sd':'Ortalama fark / train std','ks_statistic':'KS istatistiği'}
    return '| '+' | '.join(labels.get(str(c),str(c)) for c in df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(x) for x in row)+' |' for row in df.itertuples(index=False,name=None))


def integrity(subset,split):
    path=DEFAULT_DATA_DIR/f'{split}_{subset}.txt'
    widths=[len(line.split()) for line in path.read_text().splitlines() if line.strip()]
    raw=pd.read_csv(path,sep=r'\s+',header=None);raw.columns=COLUMN_NAMES
    engine=[]
    for u,g in raw.groupby(U,sort=False):
        cycles=g[T].to_numpy();diff=np.diff(cycles)
        engine.append(dict(split=split,unit_number=int(u),rows=len(g),first_cycle=int(cycles[0]),last_cycle=int(cycles[-1]),
            starts_at_one=bool(cycles[0]==1),strictly_increasing=bool(np.all(diff>0)),
            consecutive=bool(np.all(diff==1)),missing_cycles=int(np.maximum(diff-1,0).sum()),
            repeated_cycles=int(g[T].duplicated().sum()),missing_values=int(g.isna().sum().sum())))
    ids=raw[U].drop_duplicates().to_numpy()
    record=dict(split=split,rows=len(raw),columns=len(raw.columns),engines=len(ids),
        missing_values=int(raw.isna().sum().sum()),nonfinite_values=int((~np.isfinite(raw.to_numpy())).sum()),
        invalid_width_lines=sum(w!=26 for w in widths),duplicate_engine_cycle=int(raw.duplicated([U,T]).sum()),
        duplicate_full_rows=int(raw.duplicated().sum()),engine_ids_consecutive=bool(np.array_equal(ids,np.arange(1,len(ids)+1))),
        sorted_engine_cycle=bool(raw.sort_values([U,T]).index.equals(raw.index)),
        all_engines_start_at_one=all(e['starts_at_one'] for e in engine),all_cycles_consecutive=all(e['consecutive'] for e in engine),
        missing_cycles=sum(e['missing_cycles'] for e in engine),sha256=file_digest(path),sha256_matches=file_digest(path)==FILE_SHA256[path.name])
    record['passed']=all(record[k] for k in ['engine_ids_consecutive','sorted_engine_cycle','all_engines_start_at_one','all_cycles_consecutive','sha256_matches']) and not any(record[k] for k in ['missing_values','nonfinite_values','invalid_width_lines','duplicate_engine_cycle','missing_cycles'])
    return record,engine


def main(subset, *, rebuild_notebook=False):
    sub=subset.lower();out=ROOT/f'results/{sub}/eda';report=ROOT/f'reports/{sub}';report.mkdir(parents=True,exist_ok=True)
    train=load_subset(subset);test=load_subset(subset,'test',labels=False)
    checks=[];engines=[]
    for split in ['train','test']:
        c,e=integrity(subset,split);checks.append(c);engines+=e
    pd.DataFrame(checks).to_csv(out/'data_integrity.csv',index=False)
    pd.DataFrame(engines).to_csv(out/'engine_integrity.csv',index=False)
    pd.concat([pd.DataFrame({'column':COLUMN_NAMES,'missing':d[COLUMN_NAMES].isna().sum().to_numpy(),'unique':d[COLUMN_NAMES].nunique().to_numpy()}).assign(split=s) for s,d in [('train',train),('test',test)]]).to_csv(out/'column_integrity.csv',index=False)
    assert all(c['passed'] for c in checks)
    correlations=pd.read_csv(out/'sensor_correlations.csv');variances=pd.read_csv(out/'sensor_variances.csv')
    # Per-engine variation: pool no motor correlations into a single purported independent sample.
    rows=[]
    for method in ['raw',*methods(subset)]:
        frame=train if method=='raw' else processor(method).fit(train).transform(train)
        for u,g in frame.groupby(U):
            for sensor in SENSORS:
                valid=g[sensor].std(ddof=0)>1e-8 and g[sensor].nunique()>1
                for target in ['RUL_raw','RUL_125']:
                    for stat in ['pearson','spearman']:
                        value=g[sensor].corr(g[target],method=stat) if valid and g[target].nunique()>1 else np.nan
                        rows.append(dict(stage=method,unit_number=int(u),sensor=sensor,target=target,statistic=stat,correlation=value))
    mc=pd.DataFrame(rows);mc.to_csv(out/'per_engine_correlations.csv',index=False)
    grouped=mc.groupby(['stage','sensor','target','statistic']).correlation
    stats=grouped.agg(valid_engines='count',median='median',minimum='min',maximum='max').reset_index()
    q=grouped.quantile([.25,.75]).unstack().rename(columns={.25:'q25',.75:'q75'}).reset_index()
    stats=stats.merge(q);stats.to_csv(out/'per_engine_correlation_summary.csv',index=False)
    normalized=methods(subset)[0];key=correlations[(correlations.stage=='raw')&(correlations.condition=='all')].set_index('sensor').loc[SENSORS]
    norm=correlations[(correlations.stage==normalized)&(correlations.condition=='all')].set_index('sensor').loc[SENSORS]
    var=variances[(variances.stage=='raw')&(variances.split=='train')&(variances.condition=='all')].set_index('sensor').loc[SENSORS]
    local=variances[(variances.stage=='raw')&(variances.split=='train')&(variances.condition!='all')].groupby('sensor').variance.max().reindex(SENSORS)
    motor=stats[(stats.stage==normalized)&(stats.target=='RUL_raw')&(stats.statistic=='spearman')].set_index('sensor').loc[SENSORS]
    table=pd.DataFrame({'Sensör':range(1,22),'Genel varyans':var.variance.to_numpy(),'En büyük koşul içi varyans':local.to_numpy(),
        'Pearson ham':key.pearson.to_numpy(),'Spearman ham':key.spearman.to_numpy(),'Spearman normalize':norm.spearman.to_numpy(),
        'Motor medyanı':motor['median'].to_numpy(),'Motor Q25':motor.q25.to_numpy(),'Motor Q75':motor.q75.to_numpy()})
    table.to_csv(out/'sensor_summary_for_report.csv',index=False)
    signs=[]
    for sensor,g in mc[(mc.stage==normalized)&(mc.target=='RUL_raw')&(mc.statistic=='spearman')].groupby('sensor'):
        v=g.correlation.dropna()
        signs.append({'Sensör':sensor,'r > 0.3 motor':int((v>.3).sum()),'r < -0.3 motor':int((v<-.3).sum()),'Geçerli motor':len(v)})
    sign_table=pd.DataFrame(signs)
    sign_table.to_csv(out/'motor_correlation_directions.csv',index=False)
    mixed=sign_table[(sign_table['r > 0.3 motor']>0)&(sign_table['r < -0.3 motor']>0)]
    sizes=pd.read_csv(out/'engine_lengths.csv');lengths=sizes.groupby('split').observed_cycles.agg(['count','min','median','mean','max']).reset_index()
    lengths.to_csv(out/'lifetime_summary.csv',index=False)
    # Two compact extra plots: redundancy and cross-engine variation.
    fig,ax=plt.subplots(figsize=(9,7));mat=train[SENSORS].corr();im=ax.imshow(mat,vmin=-1,vmax=1,cmap='coolwarm');ax.set_xticks(range(21),range(1,22));ax.set_yticks(range(21),range(1,22));ax.set_title(f'{subset}: raw sensor Pearson correlation');fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(out/'09_sensor_redundancy.png',dpi=140);plt.close(fig)
    mat.to_csv(out/'sensor_sensor_pearson_raw.csv')
    fig,ax=plt.subplots(figsize=(11,4));x=np.arange(1,22);ax.vlines(x,table['Motor Q25'],table['Motor Q75'],color='#4c78a8',lw=3);ax.scatter(x,table['Motor medyanı'],color='#e45756');ax.axhline(0,color='grey',lw=.5);ax.set(ylim=(-1,1),xlabel='Sensor',ylabel='Spearman RUL (median and IQR)',title=f'{subset}: per-engine associations after {normalized}');ax.set_xticks(x);fig.tight_layout();fig.savefig(out/'10_engine_correlation_spread.png',dpi=140);plt.close(fig)
    shifts=pd.read_csv(out/'train_test_sensor_shift.csv');shift=shifts[(shifts.stage==normalized)&(shifts.condition=='all')].copy();shift['absolute_shift']=shift.mean_shift_over_train_sd.abs();shift=shift.sort_values('absolute_shift',ascending=False).head(6)[['sensor','mean_shift_over_train_sd','ks_statistic']]
    summary=json.loads((out/'summary.json').read_text());prep=json.loads((ROOT/f'results/{sub}/preprocessing/verification.json').read_text())
    compact=pd.DataFrame([{'Bölüm':c['split'],'Satır':c['rows'],'Motor':c['engines'],'Eksik değer':c['missing_values'],'Tekrar motor/çevrim':c['duplicate_engine_cycle'],'Eksik çevrim':c['missing_cycles'],'Sıra doğru':c['sorted_engine_cycle'],'Kontrol':c['passed']} for c in checks])
    conditions=pd.read_csv(out/'condition_counts.csv');trans=pd.read_csv(out/'engine_transition_rates.csv')
    transition_summary=trans.groupby('split').agg(motors=(U,'count'),min_conditions=('conditions_seen','min'),max_conditions=('conditions_seen','max'),mean_transition_rate=('transition_rate','mean'),min_transitions=('transitions','min'),max_transitions=('transitions','max')).reset_index()
    transition_summary.to_csv(out/'transition_summary.csv',index=False)
    short=pd.read_csv(out/'short_test_engines.csv')
    lines=[f'# {subset} — veri kalitesi, EDA ve ön işleme raporu','## Kısa sonuç',
        f"Eğitim {summary['train_engines']} motor / {summary['train_rows']:,} kayıt; test {summary['test_engines']} motor / {summary['test_rows']:,} kayıt. Eksik değer, yinelenen motor–çevrim, sıra bozukluğu ve çevrim boşluğu kontrolleri geçti. Hiçbir satır doldurulmadı, silinmedi veya yeniden sıralanmadı.",
        f"{('Tek çalışma koşulu' if subset=='FD003' else 'Altı çalışma koşulu')}, iki bozulma modu. Standart dosyalarda motor/çevrim bazlı bozulma türü etiketi yok; bu yüzden kümeler arıza sınıfı olarak yorumlanmaz.",
        f"40 çevrimden kısa test geçmişi: {len(short)} motor. EDA sabit sensör adayları: {', '.join(summary['constant_candidates']) or 'yok'}. Henüz sensör çıkarılmadı; 21 sensör korunuyor.",
        '## 1. Ham veri bütünlüğü',md(compact),
        'Her dosyada 26 sütun (motor, çevrim, 3 operasyon ayarı, 21 sensör) kontrol edildi. Motor numaraları 1’den başlayıp ardışık; çevrimler her motorda 1’den başlayıp kesintisiz artıyor. Dosya SHA-256 değerleri sabit kaynakla eşleşiyor. Test ve train motor kimlikleri ayrı kimlik alanlarıdır: aynı numara aynı motor anlamına gelmez.',
        'Motor bazındaki bütün kontroller [engine_integrity.csv](../../results/'+sub+'/eda/engine_integrity.csv) içinde; sütun kontrolleri [column_integrity.csv](../../results/'+sub+'/eda/column_integrity.csv) içinde.',
        '## 2. Ömür ve gözlem uzunlukları',md(lengths),
        'Eğitim uzunluğu arızaya kadar tam gözlemdir. Test uzunluğu kesilmiş geçmiş olduğundan gerçek motor ömrü değildir. Bu iki dağılımın farklı olması tek başına veri hatası değildir.',
        md(short[['unit_number','observed_cycles']]) if len(short) else 'Bütün test motorlarında en az 40 çevrim var.',
        'Kısa motorlar sessizce toplam test değerlendirmesinden çıkarılamaz. Şimdilik yalnız raporlanır; padding uygulanmadı. Resmî testte son gözlem noktası ölçümü ayrı bir değerlendirmedir.',
        '## 3. Operasyon koşulları',
        'FD003 için K-Means kullanılmadı. Tek koşul etiketi 0 yalnız betimsel tablolama içindir; küçük ayar titreşimleri altı rejim olarak kümelenmedi.' if subset=='FD003' else 'K-Means: yalnız operasyon ayarları, eğitim-fit StandardScaler, k=6, n_init=10, seed=42. Koşullar merkezlerin sırasına göre adlandırılır; fiziksel arıza türü değildir.',
        md(conditions),md(transition_summary),
        'Motor bazında bütün koşul adetleri/oranları ve geçişler engine_condition_frequencies.csv ile engine_transition_rates.csv içindedir. Geçiş hesabı yalnız aynı motorun ardışık çevrimleri arasındadır.',
        '## 4. Sensör özeti',md(table),
        'Korelasyonlar eğitim verisindendir. Ham ve 125-tavanlı RUL için Pearson/Spearman, her koşul ve her normalizasyon ayrı CSV tablolarındadır. Buradaki motor medyanı/Q25/Q75, normalize sensörün gerçek RUL ile motor içi Spearman ilişkisidir; motorlar arası değişkenliği gösterir. Sabit sütunların tanımsız korelasyonu sıfır yapılmaz (—).',
        'Düşük genel korelasyon tek başına eleme gerekçesi değildir. Farklı motor örüntüleri ve koşul karışımı ilişkileri maskeleyebilir; yüksek sensörler arası korelasyon da otomatik eleme nedeni değildir. Ablation için model eğitimi gerekir ve bu aşamada yapılmadı.',
        'Aynı sensörde bazı motorlarda pozitif, bazılarında negatif ilişki bulunan örnekler (|r| > 0,3 yalnız betimsel eşiktir; arıza sınıfı çıkarımı yapılmaz):',md(mixed),
        '## 5. Normalizasyon ve dağılım farkları',
        'FD003: StandardScaler yalnız sensörlerde. Pozitif doğrusal standardizasyon Pearson/Spearman korelasyonunu değiştirmez.' if subset=='FD003' else 'FD004: condition-wise z-score ve healthy-baseline ayrı seçeneklerdir. Healthy-baseline her eğitim motorunun ilk 20 çevrimi üzerinden koşul bazlı ortalama ve standart sapmadır; doğrulanmış sağlıklı etiket değildir. Bir koşulda 5’ten az referans satırı varsa işlem hata verir; validation’dan tamamlama yapılmaz. Referans sayıları split_summary.csv ve preprocessor.json dosyalarında görülür. Sayısal sabit ölçekler (<1e-8) 1 yapılır ve işaretlenir.',
        'Koşul içi pozitif doğrusal normalizasyon o koşulun korelasyonunu değiştirmez; koşulların toplamında ilişki değişebilir. Normalizasyondan sonra yüksek korelasyon, bağımsız model başarısı kanıtı değildir.',
        'Normalize train/test farkı en belirgin altı sensör (mutlak ortalama farkı / train std sıralaması):',md(shift),
        'KS istatistiği betimseldir; bağımlı çevrimler üzerinden p-değeriyle anlamlılık iddia edilmez. Testin kesilmiş olması yaş dağılımını değiştirir. Test grafikleri sensör/model seçimi için kullanılmaz.',
        '## 6. Model aşamasına hazır ön işleme',
        f"{prep['preprocessors_fitted']} bağımsız eğitim-fit ön işlemci doğrulandı. Dış 5-fold / iç 3-fold, motor bazlıdır. Her yöntem için 15 inner-training ve 5 outer-training fit vardır. EDA’nın bütün train üzerinde öğrendiği dönüşümler CV girdisi olarak kullanılamaz.",
        'Pencere 40, eğitim/validation/dış değerlendirme adımı 5, RUL tavanı 125. Her çevrim kendi koşuluna göre dönüştürülür; motorun kronolojik sırası bozulmadan pencerelenir. Hedef pencerenin son çevrimindeki RUL’dur. Koşulları ayrı filtreleyip çevrimleri bitiştirmek yasaktır.',
        'Operasyon ayarları FD004 koşul belirleme girdisidir; varsayılan model penceresi 21 sensördür. Model için nihai sensör listesi ayrıca kararlaştırılacak. Hedef standardizasyonu bu aşamada uygulanmadı; model isterse yalnız eğitim motorlarından öğrenilir.',
        'Resmî test RUL dosyası yalnız ayrı etiket bütünlüğü kontrolünde okundu; EDA korelasyonunda ve ön işlemci fitinde kullanılmadı. Model eğitimi, performans ölçümü veya arıza sınıflandırması yapılmadı.',
        '## 7. Smoothing kararı',
        'Bu hazırlıkta smoothing yok. FD001/FD003’te gürültüyü azaltabilir fakat bozulma sinyalini geciktirebilir. FD002/FD004’te ham değerlerin koşullar arası ortalaması farklı rejimleri karıştırır. Gerekirse sonradan ayrı, iç CV ile seçilen bir deney yapılır: motor sınırını aşmayan, yalnız geçmiş/mevcut çevrimi kullanan filtre. Merkezli pencere geleceği kullanır; kullanılmaz. Koşul normalizasyonu sonrasında bile geçiş ve gecikme etkileri kontrol edilmelidir.',
        '## 8. Sade grafikler']
    for name in sorted(out.glob('*.png')):lines.append(f'![{name.stem}](../../results/{sub}/eda/{name.name})')
    (report/'eda.md').write_text('\n\n'.join(lines)+'\n')
    (report/'report_ready_tables.md').write_text(f'# {subset} — rapora aktarılabilir özet tablolar\n\n'+ '\n\n'.join([md(compact),md(lengths),md(conditions),md(transition_summary),md(table),md(shift)])+'\n')
    save_json(out/'integrity_verification.json',dict(passed=True,checks=checks,source_order_preserved=True,smoothing_applied=False))
    dest = ROOT / 'notebooks' / sub / '01_eda_preprocessing.ipynb'
    if rebuild_notebook or not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        write_notebook(subset, sub, dest, rebuild_notebook)
    print(subset,compact.to_string(index=False),flush=True)


def write_notebook(subset, sub, dest, rebuild_notebook):
    # Notebook is an output viewer, no training or global EDA fits exported to CV.
    nb=nbformat.v4.new_notebook();nb.metadata.kernelspec={'display_name':'Python 3','language':'python','name':'python3'}
    nb.cells=[nbformat.v4.new_markdown_cell(f'# {subset} — EDA ve veri bütünlüğü\nAşağıdaki tablolar ve grafikler doğrulanmış rapor çıktılarıdır. Model eğitimi yapılmaz.'),nbformat.v4.new_code_cell(f"from pathlib import Path\nimport pandas as pd\nfrom IPython.display import display, Image\nROOT=Path.cwd()\nwhile not (ROOT/'src/data_loader.py').exists():\n    if ROOT==ROOT.parent: raise RuntimeError('Repository root not found')\n    ROOT=ROOT.parent\nOUT=ROOT/'results/{sub}/eda'\nfor name in ['data_integrity','lifetime_summary','condition_counts','transition_summary','sensor_summary_for_report']:\n    print(name)\n    display(pd.read_csv(OUT/f'{{name}}.csv'))"),nbformat.v4.new_code_cell("for p in sorted(OUT.glob('*.png')):\n    display(Image(filename=str(p)))")]
    publish_notebook(dest, nb, rebuild=rebuild_notebook)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--subset', required=True, choices=['FD003', 'FD004'])
    add_rebuild_option(parser)
    args = parser.parse_args()
    main(args.subset, rebuild_notebook=args.rebuild_notebook)
