# Pre-training data quality: CC-MAIN-2026-43, 80 WET files

## Funnel

![funnel](funnel.png)

| stage | docs | % of previous | tokens | % of English tokens |
|---|---:|---:|---:|---:|
| Raw WET records | 1,696,895 | 100.0% |  |  |
| English (fastText LID >= 0.65) | 593,410 | 35.0% | 970,348,785 | 100.0% |
| + Gopher / C4 / FineWeb heuristics | 101,702 | 17.1% | 145,864,520 | 15.0% |
| + exact dedup | 100,361 | 98.7% | 144,268,624 | 14.9% |
| + MinHash-LSH fuzzy dedup | 96,081 | 95.7% | 139,386,306 | 14.4% |
| + top 30% by fastText (DCLM) | 28,825 | 30.0% | 63,462,879 | 6.5% |
| + top 30% by edu classifier (FineWeb-Edu) | 28,825 | 30.0% | 49,967,894 | 5.1% |

(quality rows are each relative to the fuzzy-dedup pool; they are alternatives, not sequential)

## Why documents were removed (first failing rule)

| rule | docs | % of English |
|---|---:|---:|
| `fineweb:char_dup_ratio` | 148,315 | 24.99% |
| `c4:too_few_sentences` | 122,987 | 20.73% |
| `gopher_rep:dup_line_frac` | 54,145 | 9.12% |
| `fineweb:line_punct_ratio` | 45,115 | 7.60% |
| `gopher_rep:dup_5gram` | 33,569 | 5.66% |
| `c4:curly_bracket` | 21,859 | 3.68% |
| `fineweb:short_line_ratio` | 19,043 | 3.21% |
| `gopher_rep:dup_line_char_frac` | 12,548 | 2.11% |
| `gopher_q:alpha_words` | 12,256 | 2.07% |
| `gopher_rep:dup_6gram` | 3,363 | 0.57% |
| `gopher_rep:dup_10gram` | 3,160 | 0.53% |
| `gopher_rep:dup_9gram` | 2,706 | 0.46% |
| `gopher_rep:dup_8gram` | 2,612 | 0.44% |
| `gopher_rep:dup_7gram` | 2,452 | 0.41% |
| `c4:lorem_ipsum` | 2,150 | 0.36% |
| `gopher_rep:top_4gram` | 1,272 | 0.21% |
| `gopher_q:ellipsis_lines` | 1,066 | 0.18% |
| `gopher_q:too_few_words` | 934 | 0.16% |
| `gopher_rep:top_3gram` | 927 | 0.16% |
| `gopher_rep:top_2gram` | 655 | 0.11% |
| `gopher_q:stop_words` | 342 | 0.06% |
| `gopher_q:hash_ratio` | 87 | 0.01% |
| `gopher_q:mean_word_length` | 83 | 0.01% |
| `gopher_q:ellipsis_ratio` | 50 | 0.01% |
| `gopher_q:too_many_words` | 11 | 0.00% |
| `gopher_q:bullet_lines` | 1 | 0.00% |

Non-English / low-confidence LID: 1,103,484 docs; empty: 1.

## Examples of filtered text

**`langid:da:0.18`** — http://035888.xyz/

> 狗云｜Dogssr.com ⏎ 

**`langid:en:0.38`** — http://61.143.225.110:7799/en/team/summary.aspx?TeamID=34086

> Vorwarts Brigittenau Team Information——NowGoal.Com ⏎ SELECT TEAM ⏎ Profile ⏎ Schedule ⏎ Player Stat. ⏎ League Stat. ⏎ 球队介绍 ⏎ 

**`langid:ru:0.99`** — http://bogemia.by/tury/aviatur-v-kazan

> Открывай Алтай. Туры по России от БогемияТрэвел ⏎ Перейти к основному содержанию ⏎ $ 3.10€ 3.48100₽ 3.72 ⏎ Пн-Пт 09:00 - 19:00 \| ⏎ +375 29 196-92-35 ⏎ Контактная информация ⏎ +375 29 196-92-35 ⏎ +375 33 387-02-98 ⏎ +375 17 399-79-73 ⏎ Не дозвонились ? Заказать звонок ⏎ Время работы: Пн-Чт 09:00 - 19:00, Пт- 09:00 - 18:00 ⏎ Сб., Вс. выходной (возможна встреча по предварительной записи) ⏎ 220030 Республика Беларусь, Минск, ⏎ ул. Энгельса 34, офис 110 (1 -й этаж), офис 301 (3- й этаж) ⏎ Онлайн-консультации: ⏎ TELEGRAM-бот ⏎ +375 

**`fineweb:line_punct_ratio`** — http://functionalnerds.com/tag/chuck-dixon/

> chuck dixon Archives - The Functional Nerds ⏎ Home ⏎ About ⏎ 2023 Hugo Nomination Consideration ⏎ Hosts ⏎ Contributors ⏎ Patreon ⏎ Subscribe ⏎ Welcome to ⏎ The Functional Nerds ⏎ New episodes every Tuesday. Be sure to use the sidebar link to subscribe via iTunes so you never miss out on an episode. ⏎ More ⏎ FN Patreon ⏎ Support the Show! ⏎ More ⏎ Tracy's 100th ⏎ Ep #542 ⏎ More ⏎ Nerd News Roundup-May 16 2010 ⏎ On May 16, 2010, in News, by Patrick Hester ⏎ Nerd Worthy News SciFi & Fantasy Dallas News: Charlaine Harris not done with Soo

**`fineweb:char_dup_ratio`** — http://microcar.org/forum/index.php?PHPSESSID=07a860c88a1cc7cbff516f46b7d82869&action=credits

> Credits ⏎ Microcar Discussion Forum ⏎ Welcome, Guest. Please login or register. ⏎ 1 Hour 1 Day 1 Week 1 Month Forever ⏎ Login with username, password and session length ⏎ News: ⏎ Home ⏎ Help ⏎ Search ⏎ Login ⏎ Register ⏎ Microcar Discussion Forum ⏎ Credits ⏎ Simple Machines wants to thank everyone who helped make SMF 2.0 what it is today; shaping and directing our project, all through the thick and the thin. It wouldn't have been possible without you. This includes our users and especially Charter Members - thanks for in

**`c4:too_few_sentences`** — http://pjauto.com.cn/news.aspx?C=06

> News- PJ AUTO High Brightness Mirror Monitor \| Parking Sensor \| Rear View / Front View Backup Camera_车韵官网 ⏎ 中文版丨English ⏎ HOME ⏎ ABOUT US ⏎ PRODUCT ⏎ DOWNLOAD ⏎ CONTACT ⏎ SUPPORT ⏎ + News ⏎ Your Location : News > NewsNews ⏎ View Epidemic prevention process ⏎ View ⏎ View congratulations to PJ-AUTO for acquiring the ISO9001:2008 certificate ⏎ View Awarded the recommendation by the global source analysts ⏎ View Interviewed by China Daily reporter ⏎ View PJ-Auto attended Alibaba outdoor training activity ⏎ View PJ-AUTO attended th

**`gopher_rep:dup_5gram`** — http://pravednitranzistor.com/category/obrazovanje/

> Obrazovanje - Pravedni tranzistor ⏎ Vesti ⏎ Frekvencije ⏎ Zdravlje ⏎ Inkluzija ⏎ Pravda ⏎ Obrazovanje ⏎ Razvoj ⏎ Kultura ⏎ Mladi ⏎ Ekonomija ⏎ Program ⏎ Strategije i planovi ⏎ Zakoni i propisi ⏎ Izveštaji i studije ⏎ EU dokumenti ⏎ Regionalni dokumenti ⏎ Lokalni planovi i odluke ⏎ Komentar ⏎ Slušaonica ⏎ Broadband ⏎ O nama ⏎ 0 ⏎ Your Bookmarks ⏎ 1 1 ⏎ Sorry, you have no bookmarks yet. ⏎ Check all (0) ⏎ Search for: ⏎ 0 ⏎ Search for: ⏎ Vesti ⏎ Frekvencije ⏎ Zdravlje ⏎ Inkluzija ⏎ Pravda ⏎ Obrazovanje ⏎ Razvoj ⏎ Kultura ⏎ Mladi ⏎ Ekonomija ⏎ Program ⏎ Strategije i planovi ⏎ Zakoni

**`gopher_rep:dup_9gram`** — http://www.realitytvkids.com/2016/01/discussion-thread-kate-plus-8-kates.html?showComment=1453918698320

> 15 Minutes, Gosselin Style: Discussion Thread: Kate Plus 8 "Kate's Advice" ⏎ Tuesday, January 26, 2016 ⏎ Discussion Thread: Kate Plus 8 "Kate's Advice" ⏎ Kate Plus 8 ⏎ Kate's Advice10:00 PM on TLC, 1 hr 2 min 2016 TV-PG ⏎ Kate watches her younger self in clips from previous seasons and discusses her evolution as a mother and a person. ⏎ Sediments by Realitytvkids.com ~ Administrator at 6:34 PM ⏎ 1515 sediments (sic) from readers: ⏎ «Oldest ‹Older 1 – 200 of 1515 Newer› Newest» ⏎ Realitytvkids.com ~ Administrator 

**`c4:lorem_ipsum`** — https://2deep4me.com/brands/

> Brands – 2 Deep 4 Me ⏎ Skip to content ⏎ Home ⏎ About ⏎ Portfolio ⏎ Brands ⏎ Impact ⏎ Contact ⏎ Facebook ⏎ YouTube ⏎ Twitter ⏎ Instagram ⏎ Join my team ⏎ Toggle Menu ⏎ Brands & Partners ⏎ Lorem ipsum dolor sit amet, consectetur adipiscing elit. Ut elit tellus, luctus nec ullamcorper mattis, pulvinar dapibus leo. ⏎ Lorem Ipsum Dolor Sit Amet. ⏎ Read More ⏎ Lorem Ipsum Dolor Sit Amet. ⏎ Read More ⏎ Lorem Ipsum Dolor Sit Amet. ⏎ Read More ⏎ Lorem Ipsum Dolor Sit Amet. ⏎ Read More ⏎ Lorem Ipsum Dolor Sit Amet. ⏎ Read More ⏎ Lorem Ipsum Dolor Sit Amet

**`gopher_rep:dup_line_frac`** — https://3-brothers.com/categories/sub-categories/products/products-details/halo-l-fixed-framed

> Halo-L / Fixed & Framed ⏎ Big. Brilliant. Bright ⏎ × ⏎ About us ⏎ Products ⏎ Indoor Lighting ⏎ Panel Lighting ⏎ Downlights ⏎ Surface-mounted ⏎ Show more... ⏎ Outdoor Lighting ⏎ Step Lights ⏎ Window Light ⏎ Wall Mounted ⏎ Show more... ⏎ Street Lighting ⏎ Luxor ⏎ Candela ⏎ Lumina ⏎ Projects ⏎ Library ⏎ Knowledge ⏎ Blogs ⏎ Recycling products ⏎ Quality assurance ⏎ Lighting Academy ⏎ Media center ⏎ News ⏎ Videos ⏎ Events ⏎ Catalogues Hub ⏎ Reach us ⏎ Locations ⏎ Careers ⏎ Contact Us ⏎ Be a distributor ⏎ Sign in Sign up Get quotation ⏎ English ⏎ العربية ⏎ Français ⏎ Deutsch ⏎ Job A

**`gopher_rep:top_4gram`** — https://acesiding.net/flat-foam-or-single-ply-roofing-repair/EastHaven-TEXAS/

> East Haven, TX Flat, Foam, or Single Ply Roofing - Repair Services: Ace Roofing Siding Remodeling 409-860-4333 ⏎ Call 409-860-4333 ⏎ East Haven, TX "Flat, Foam, or Single Ply Roofing - Repair" Services ⏎ "Flat, Foam, or Single Ply Roofing - Repair" Services in the East Haven, TX area for years. ⏎ Home \| About Ace Roofing Siding Remodeling \| Contact Us ⏎ Choose a local East Haven, TX company that handles "Flat, Foam, or Single Ply Roofing - Repair" Services ⏎ If you need "Flat, Foam, or Single Ply Roofing - 

**`c4:curly_bracket`** — https://aynrandcontrahumannature.blogspot.com/2011/06/notes-on-cultism-in-logical-leap-why.html?showComment=1309017480783

> Ayn Rand Contra Human Nature: Notes On Cultism in The Logical Leap: Why Anonymous Objectivists Can't Read. ⏎ Friday, June 17, 2011 ⏎ Notes On Cultism in The Logical Leap: Why Anonymous Objectivists Can't Read. ⏎ In reply to this post, an Anon Rand fan writes: ⏎ I see that Daniel Barnes is still doing his dishonest blathering. ⏎ He writes: “On p26, Harriman claims that, using this unique Randian inductive method, from a single observation of paper burning in a fireplace, we can conclude that the statement 

**`gopher_q:alpha_words`** — https://beatnheart.blogspot.com/2011/12/

> Beatnheart: 12/1/11 - 1/1/12 ⏎ Beatnheart ⏎ Saturday, December 31, 2011 ⏎ Well it sure wasn't dull ⏎ 2011 is a year I'll never forget. I lost my mom...a big, ginormous event in any ones life. I am still not settled down from that and am dealing with it on a daily basis in the best way that I can. ⏎ I got a job in the corporate world, and found out soon enough that I am not cut out for that... ⏎ That suited me about as much as the size X sweatpants I used to wear. I lost 20lbs... Goodbye, farewell, auf wiede

**`fineweb:short_line_ratio`** — https://blueskyprofessional.com/pages/gel-paint-tutorial

> Gel Paint Tutorial \| Step-by-Step \| Bluesky Professional ⏎ Skip to content ⏎ Submit ⏎ Close search ⏎ Bluesky Professional ⏎ Home ⏎ Catalog ⏎ Classic Gel Colours ⏎ 392 Core Collection ⏎ 488 Core Collection ⏎ Summer Party Collection ⏎ Spring Breeze Collection ⏎ Pastel Neon ⏎ Functional Products ⏎ Builder Gel ⏎ Hard Gel ⏎ Gum Gel ⏎ Gum Gel Introduction Set ⏎ Special Effect Gels ⏎ Temperature Change ⏎ Glaze Gel ⏎ Nail Art Products ⏎ 4D Gel ⏎ AquaColor Pens ⏎ Blossom Gel ⏎ Emboss Gel ⏎ Gel Paint ⏎ Matrix Gel ⏎ Accessories ⏎ Lamp ⏎ Files and Buffers ⏎ Colour Cha

## Largest near-duplicate clusters (MinHash-LSH)

- cluster of **478** — https://forsale.godaddy.com/forsale/alojamentouniversitario.com?utm_source=TDFS_BINNS2&utm_medium=parkedpages&utm_campaign=x_corp_tdfs-binns2_base&traffic_type=TDFS_BINNS2&traffic_id=binns2&: _alojamentouniversitario.com is for sale — Buy for $9,888 or make an offer | GoDaddy 4.5 out of 5 The domain name is for sale! Get this domain Own it today for $_
- cluster of **478** — https://forsale.godaddy.com/forsale/brzo.xyz: _brzo.xyz is for sale — Buy now for $259 | GoDaddy 4.5 out of 5 The domain name is for sale! Get this domain Own it today for $259 and make it yours. Free transa_
- cluster of **478** — https://forsale.godaddy.com/forsale/inbetweenbook.com?utm_source=TDFS_BINNS2&utm_medium=parkedpages&utm_campaign=x_corp_tdfs-binns2_base&traffic_type=TDFS_BINNS2&traffic_id=binns2&: _inbetweenbook.com is for sale — Buy for $11,999, Lease, or Offer | GoDaddy 4.5 out of 5 The domain name is for sale! Get this domain Own it today for $11,999, o_
- cluster of **158** — http://www.ubstudios.com/forum/phpBB2/ucp.php?mode=terms&sid=bf8b5d4b08e6317e0979590a2d5c65c7: _The Ubstudios.com Forums... Milo would be proud. Skip to content By accessing “Ubstudios.com” (hereinafter “we”, “us”, “our”, “Ubstudios.com”, “http://www.ubstu_
- cluster of **158** — https://nisscan.com/phpBB3/ucp.php?mode=terms&sid=4f694b6774c129609c3485a37b924f30: _Diagnostic software for Nissan ECUs Skip to content By accessing “nisscan.com” (hereinafter “we”, “us”, “our”, “nisscan.com”, “https://nisscan.com/phpBB3”), you_
- cluster of **158** — https://www.daphne-emu.com:9443/phpBB3/ucp.php?mode=register&sid=03f16993997172fe1b3c92d0c2781d07: _DAPHNE - User Control Panel - Register Skip to content DAPHNE - Registration By accessing “DAPHNE” (hereinafter “we”, “us”, “our”, “DAPHNE”, “https://www.daphne_
- cluster of **152** — https://avtolendooo.ru/vparts/LAND%20ROVER/1331076: _Access Restricted | Security Check ðŸ›¡ï¸� Access Restricted Our automated security system has temporarily restricted access to /vparts/LAND%20ROVER/1331076. Th_
- cluster of **152** — https://all-parts.parts/parts/GENERAL%20MOTORS/85602244: _Access Restricted | Security Check ðŸ›¡ï¸� Access Restricted Our automated security system has temporarily restricted access to /parts/GENERAL%20MOTORS/85602244_
- cluster of **152** — https://complex-auto.ru/MITSUBISHI: _Access Restricted | Security Check ðŸ›¡ï¸� Access Restricted Our automated security system has temporarily restricted access to /MITSUBISHI. This can happen due_

**fastText classifier training:** `{
 "n_pos": 100000,
 "n_neg": 35808,
 "val_n": 6790,
 "val_accuracy": 0.9923416789396171,
 "model": "/workspace/pre-train-data-quality/models/quality_fasttext_data_pilot.bin",
 "seconds": 78.8
}`

**Edu classifier training:** `{
 "n": 60000,
 "val_mse": 0.26573434472084045,
 "val_f1_at_3": 0.3364485981308411,
 "seconds": 52.8,
 "model": "/workspace/pre-train-data-quality/models/quality_edu_head_data_pilot.pt"
}`

## Models trained on each arm (identical architecture and token budget)

| arm | seeds | hellaswag | arc_easy | arc_challenge | piqa | winogrande | openbookqa | **avg** | Δ vs a1_langid |
|---|---|---|---|---|---|---|---|---|---|
| a1_langid | 1 | 26.3 | 25.8 | 26.5 | 50.3 | 50.4 | 27.6 | **34.47** | +0.00 |
| a2_heuristics | 1 | 26.0 | 26.1 | 25.3 | 50.2 | 50.3 | 27.6 | **34.24** | -0.22 |
| a3_dedup | 1 | 26.0 | 26.1 | 26.1 | 50.5 | 50.5 | 28.0 | **34.55** | +0.08 |
| a4_quality_fasttext | 1 | 25.9 | 26.3 | 25.4 | 49.5 | 48.5 | 28.0 | **33.95** | -0.52 |
| a5_quality_edu | 1 | 26.1 | 27.1 | 24.7 | 49.7 | 48.1 | 29.0 | **34.10** | -0.36 |

Scores are accuracy ×100 (acc_norm where the harness reports it; WinoGrande acc), 0-shot. Per-task stderr at this model size is ~1–1.5 points, so average differences below ~0.5 are noise.
