# Affiliation marks

Retrieved on 2026-10-17. Used to identify the paper authors' affiliations.
The displayed marks contain institution names, are stored locally, and need no
external requests. Raw references are retained in `evidence/affiliation-logos/`.

- **Fudan University:** `fudan-blue-wordmark.svg` combines a vector seal with the
  university's prescribed English lettering from its visual identity guide.
  Only blue lettering is extracted; gray measurement rules and the guide's
  rectangular outline are excluded. The lettering has a transparent background,
  is embedded at more than 3× its displayed resolution, and retains its original
  proportions. The seal remains vector artwork.
  - Identity guide: https://www.fudan.edu.cn/bsxt/list.htm
  - English lettering: https://www.fudan.edu.cn/_upload/article/images/8b/14/0021a9024c508f60cebe54801f06/4d57a308-b060-473f-8492-6ff9342ad147_d.png
  - Vector seal: https://commons.wikimedia.org/wiki/File:Fudan_University_Logo.svg
- **Microsoft:** `microsoft-wordmark.svg` is the vector wordmark used by the
  reference project page: https://saidgurbuz.github.io/deskforge/assets/logos/microsoft.svg
  - Official wordmark reference: https://uhf.microsoft.com/images/microsoft/RE1Mu3b.png
- **Shanghai Jiaotong University:** `sjtu-red-wordmark.png` uses the official
  red seal and English-name combination from the university's color identity
  sheet (A4-01). The standalone lockup is cropped away from other marks and
  guide annotations; white is made transparent while retaining the original
  red artwork. It is retained at more than 5× its displayed resolution.
  - https://vi.sjtu.edu.cn/img/vi/A4-校标组合规范/A4-01常用校标组合列表彩色稿.jpg
  - Identity reference: https://vi.sjtu.edu.cn/index.php/articles/base/4
- **Harvard University:** `harvard-wordmark.svg` is the official vector shield
  and wordmark, decoded from the inline SVG used by the official website's
  `.site-header--scrolled-in .logo__wrap` rule (dark lettering on white).
  - https://www.harvard.edu/wp-content/themes/core/assets/css/dist/theme/master.min.css

Organization names and affiliation numbers follow the current paper's main.tex.
Per the user's website update on 2026-10-17, Yifan Yang is listed with Microsoft
Research only; the first three authors carry equal-contribution asterisks, and
Yifan Yang and Xiaoqing Zheng carry corresponding-author daggers. The redundant
numbered institution-name row is omitted; institution wordmarks remain.

Regenerate the two corrected marks with `node scripts/prepare-affiliation-marks.mjs`.
Previous assets and original official references are preserved for provenance.
