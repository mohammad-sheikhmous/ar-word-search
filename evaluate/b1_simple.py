import json
from pathlib import Path
from string import ascii_uppercase
from ar_wordsearch import arabic, letters
from evaluate.cells import cell, read_together

# الإعدادات الوحيدة للتجربة. نختبر الضبابية وحدها عند 48 بكسل.
SIZES = [48, 40, 36, 32, 28, 24, 20, 16]
BLUR = [1.0, 1.5]
TARGET = 90  

# FONTS = [
#     Path("C:/Windows/Fonts/arialbd.ttf"),
#     Path("C:/Windows/Fonts/timesbd.ttf"),
#     Path("C:/Windows/Fonts/arial.ttf")
# ]

FONTS = [Path("C:/Windows/Fonts/segoeui.ttf"), Path("C:/Windows/Fonts/micross.ttf"),
         Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
         Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")]

# هدول احرف اللغتين 
AR, EN = "".join(arabic.ALPHABET), ascii_uppercase
info = {ch: (group, n, side) for ch, group, n, side in arabic.LETTERS}


def dots_of(img):
    parts = arabic.segment(img)
    if parts is None:
        return None, None  
    body, dots, _ = parts
    return len(dots), arabic.dot_side(dots, body)


def main():
    fonts = [str(f) for f in FONTS if f.is_file()]
    if not fonts:
        raise SystemExit("عدّل FONTS وضع مسار خط يدعم العربية والإنكليزية.")
    # الصف هو الحرف الحقيقي، والعمود هو الحرف المقروء. ? يعني تعذّر القراءة.
    matrices = {lang: {t: dict.fromkeys(chars + "?", 0) for t in chars}
                for lang, chars in [("AR", AR), ("EN", EN)]}
    clean, results = {}, []
    sizes = sorted(set(SIZES) | {48}, reverse=True)
    cases = [(48, 0)] + [(s, 0) for s in sizes if s != 48] + [(48, b) for b in BLUR]
    print("Fonts:", ", ".join(Path(f).name for f in fonts))
    print("  px sigma    AR%    EN%   dots%  AR_errors  lost  fewer")
    for px, sigma in cases:
        correct = {"AR": 0, "EN": 0}
        dotted = visible = lost = fewer = 0
        examples = []
        for font in fonts:
            # هون عم نمر على اللغتين العربية والانكليزية ونقرأ الحروف ونحسب الاخطاء
            for lang, chars, module in [("AR", AR, arabic), ("EN", EN, letters)]:
                #هون عم نرسم الحروف بالحجم والخط المطلوب ونضيف الضبابية اذا في
                images = [cell(t, font, px=px, blur=sigma, height=.70, ref=chars) for t in chars]
                # هون عم نقرأ حروف الخط كلها سوا متل ورقة وحدة، ونقارن مع الحروف الحقيقية
                for t, img, best in zip(chars, images, read_together(images, module)):
                    p = best[0][0]
                    # هون عم نحسب عدد المرات اللي قرأ فيها الحرف بشكل صحيح وعدد الاخطاء
                    matrices[lang][t][p] += 1
                    correct[lang] += (p == t)
                    # اذا كانت اللغة انكليزية ما في داعي نكمل باقي الحسابات الخاصة بالنقاط
                    if lang == "EN":
                        continue
                    group, n, side = info[t]
                    if not n:
                        continue
                    # ظهور النقاط يعني وجود مكوّن بالجهة الصحيحة، ولو اندمجت النقاط.
                    count, where = dots_of(img)
                    dotted += 1
                    visible += (where == side)
                    if (px, sigma) == (48, 0):
                        clean[font, t] = (p == t and where == side, count)
                    # نقارن مع نفس الحرف والخط قبل التصغير أو التنعيم.
                    ok, old_count = clean[font, t]
                    if not ok or p == t or p not in info or info[p][0] != group:
                        continue
                    if count == 0:
                        lost += 1
                    elif count and count < old_count == n and where == side:
                        fewer += 1
                    else:
                        continue
                    examples.append(dict(font=Path(font).name, true=t, read=p,
                                         before=old_count, after=count))

                    # هون عم نطبع النتائج لكل حجم وضبابية وعدد الحروف الصحيحة والخاطئة ونسبة ظهور النقاط
                    #القانون هو الصحيح = عدد الحروف الصحيحة / (عدد الحروف * عدد الخطوط)
        ar = 100 * correct["AR"] / (len(AR) * len(fonts))
        en = 100 * correct["EN"] / (len(EN) * len(fonts))
        # النقاط هي نسبة الحروف اللي ظهرت فيها النقاط بشكل صحيح من عدد الحروف اللي فيها نقاط
        dots = 100 * visible / dotted
        errors = len(AR) * len(fonts) - correct["AR"]
        print(f"{px:4} {sigma:5.1f} {ar:6.1f} {en:6.1f} {dots:7.1f} {errors:10} {lost:5} {fewer:6}")
        results.append(dict(px=px, sigma=sigma, AR_percent=round(ar, 2), EN_percent=round(en, 2),
                            dots_percent=round(dots, 2), visible=visible, dotted=dotted,
                            AR_errors=errors, lost=lost, fewer=fewer, examples=examples))

    # أصغر حجم ينجح هو وكل الأحجام الأكبر المختبرة دون ضبابية إضافية.
    minimum = None
    for row in sorted(results, key=lambda r: -r["px"]):
        if row["sigma"] != 0:
            continue
        if 100 * row["visible"] < TARGET * row["dotted"]:
            break
        minimum = row["px"]
    print(f"Minimum at {TARGET}%:", f"{minimum} px" if minimum else "not reached")
    for lang, matrix in matrices.items():
        errors = [(v, t, p) for t, cols in matrix.items() for p, v in cols.items() if t != p and v]
        top = [dict(true=t, read=p, count=v) for v,t,p in sorted(errors, reverse=True)[:5]]
        print(lang, "top confusions (true -> read):", ", ".join(
            f"{x['true']} -> {x['read']} ({x['count']})" for x in top) or "none")
        matrices[lang] = dict(top_confusions=top, rows_true_columns_read=matrix)

    print("\nOverall Evaluation:")

    for lang in ("AR", "EN"):
       matrix = matrices[lang]["rows_true_columns_read"]

       total = sum(sum(cols.values()) for cols in matrix.values())
       correct = sum(cols[t] for t, cols in matrix.items())
       errors = total - correct
       accuracy = 100 * correct / total

       print(f"{lang} Accuracy: {accuracy:.2f}%")
       print(f"{lang} Correct: {correct}/{total}")
       print(f"{lang} Errors: {errors}")

    data = dict(fonts=[Path(f).name for f in fonts], target_percent=TARGET,
                minimum_px=minimum, conditions=results, confusion_all_conditions=matrices)
    out = Path(__file__).resolve().parent.parent / "results" / "b1_simple.json"
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved:", out)


if __name__ == "__main__":
    main()
