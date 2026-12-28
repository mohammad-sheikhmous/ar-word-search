"""Every text of the application, in Arabic and English: name -> (Arabic, English)."""

LANGUAGES = ("ar", "en")
_language = "ar"


def use(name):
    global _language
    _language = name


def language():
    return _language


def tr(key, **values):
    """The text in the chosen language. {n} in a text is replaced by the value n."""
    text = TEXTS[key][LANGUAGES.index(_language)]
    return text.format(**values) if values else text


def words(n):
    """"3 words": Arabic has other forms for 1, 2, 3 to 10 and more."""
    if _language == "en":
        return "1 word" if n == 1 else f"{n} words"
    return "كلمة واحدة" if n == 1 else "كلمتان" if n == 2 else f"{n} كلمات" if 3 <= n <= 10 else f"{n} كلمة"


TEXTS = {
    "app.name": ("صائد الكلمات", "Word Hunter"),
    "app.about": ("يقرأ ورقة الحروف بالكاميرا، ويجد الكلمات، ويرسمها على الورقة نفسها.",
                  "Reads a word-search sheet with the camera, finds the words and draws them on the paper itself."),

    # ---------- the pages ----------
    "nav.home": ("الرئيسية", "Home"),
    "nav.solve": ("الحل", "Solve"),
    "nav.play": ("اللعب", "Play"),
    "nav.lab": ("المختبر", "Lab"),
    "nav.make": ("ورقة جديدة", "New sheet"),
    "nav.settings": ("الإعدادات", "Settings"),

    # ---------- home ----------
    "home.solve": ("كاميرا أو فيديو أو صورة", "Camera, video or picture"),
    "home.play": ("سابق الوقت، أو تحدَّ الآلة", "Race the clock or the machine"),
    "home.lab": ("كل مرحلة، خطوة خطوة", "Every step, one by one"),
    "home.make": ("من كلماتك، جاهزة للطباعة", "Your own words, ready to print"),
    # the letters of the sheet on the cover hide the names of the four pages
    "home.word.solve": ("الحل", "SOLVE"),
    "home.word.play": ("اللعب", "PLAY"),
    "home.word.lab": ("المختبر", "LAB"),
    "home.word.make": ("ورقة", "MAKE"),

    # ---------- a page on which nothing is open yet ----------
    "open.solve": ("وجّه الكاميرا إلى الورقة، أو اختر ملفاً. يمكنك أيضاً أن تسحب الملف وتفلته هنا.",
                   "Point the camera at the sheet, or choose a file. You can also drop a file here."),
    "open.play": ("اختر ورقة. تقرؤها الآلة لتكون الحكم، ثم يبدأ بحثك أنت.",
                  "Choose a sheet. The machine reads it to be the judge, then the search is yours."),
    "open.lab": ("اختر صورة، وشاهد كيف تتحول إلى كلمات، مرحلة بعد مرحلة.",
                 "Choose a picture, and see how it turns into words, step by step."),
    "open.examples": ("أو ابدأ بمثال", "Or start with an example"),
    "open.change": ("غيّر", "Change"),
    "drop.here": ("أفلت الملف هنا", "Drop the file here"),
    "drop.kinds": ("صورة أو فيديو أو مجلد صور أو قائمة كلمات", "A picture, a video, a folder of pictures or a word list"),

    # ---------- the examples ----------
    "example.trial_ar": ("ورقة عربية تتحرك", "Moving Arabic sheet"),
    "example.trial_en": ("ورقة إنكليزية تتحرك", "Moving English sheet"),
    "example.photo_en": ("صورة إنكليزية 12×12", "English picture 12×12"),
    "example.sheet_ar": ("ورقة عربية 13×13", "Arabic sheet 13×13"),
    "example.shadow": ("صورة هاتف في الظل", "Photo in shadow"),
    "example.turned": ("صورة هاتف مائلة", "Tilted photo"),
    "example.free": ("مسار حر 16×16", "Free path 16×16"),
    "example.old_en": ("تسجيل قديم إنكليزي", "Old video, English"),
    "example.old_ar": ("تسجيل قديم عربي", "Old video, Arabic"),
    "example.trial_note": ("كاميرا تجريبية", "Trial camera"),
    "example.picture_note": ("صورة", "Picture"),
    "example.old_note": ("فيه كتابة نسخة سابقة", "Shows an earlier version"),

    # ---------- solve ----------
    "solve.camera": ("الكاميرا", "Camera"),
    "solve.camera.note": ("مباشرة، والورقة في يدك", "Live, with the sheet in your hand"),
    "solve.video": ("فيديو", "Video"),
    "solve.video.note": ("ملف مسجّل", "A recorded file"),
    "solve.picture": ("صورة", "Picture"),
    "solve.picture.note": ("صورة واحدة", "One photo"),
    "solve.folder": ("مجلد", "Folder"),
    "solve.folder.note": ("كل ما فيه من صور", "All pictures in it"),
    "solve.examples": ("أمثلة", "Examples"),
    "solve.opening": ("أفتح المصدر…", "Opening the source…"),
    "solve.open_video": ("اختر ملف فيديو", "Choose a video file"),
    "solve.open_picture": ("اختر صورة", "Choose a picture"),
    "solve.open_folder": ("اختر مجلد صور", "Choose a folder with pictures"),
    "solve.videos": ("ملفات الفيديو", "Video files"),
    "solve.pictures": ("ملفات الصور", "Picture files"),
    "solve.free": ("مسار حر", "Free path"),
    "solve.free_tip": ("الكلمات قد تنعطف من خلية إلى أي خلية مجاورة", "Words may turn from a cell to any neighbouring cell"),
    "solve.next_path": ("المسار التالي", "Next path"),
    "solve.next_path_tip": ("لبعض الكلمات أكثر من مسار على الورقة", "Some words have several paths on the sheet"),
    "solve.numbers": ("ترتيب الحروف", "Letter order"),
    "solve.letters": ("بعين الآلة", "Machine view"),
    "solve.letters_tip": ("ما قرأته الآلة، فوق كل حرف مطبوع", "What the machine has read, over every printed letter"),
    "solve.near": ("قرّب شبكة الحروف", "Close to the letter grid"),
    "solve.points": ("نقاط التتبع", "Flow points"),
    "solve.details": ("القياسات", "Measurements"),
    "solve.snapshot": ("حفظ لقطة", "Save a snapshot"),
    "solve.inspect": ("افحصها في المختبر", "Inspect in the lab"),
    "solve.game": ("العب على هذه الورقة", "Play this sheet"),
    "solve.again": ("ابدأ من جديد", "Start again"),
    "solve.full": ("ملء الشاشة", "Full screen"),
    "solve.mirror": ("عكس الصورة", "Mirror"),
    "solve.loop": ("إعادة الفيديو عند نهايته", "Start the video again at its end"),
    "solve.next_camera": ("الكاميرا التالية", "Next camera"),
    "solve.camera_n": ("الكاميرا {n}", "Camera {n}"),
    "say.SEARCH": ("أبحث عن شبكة الحروف. أظهر الورقة كاملة.", "Looking for the letter grid. Show the whole sheet."),
    "say.LOCK": ("وجدتها. ثبّتها لحظة.", "Found it. Hold it still for a moment."),
    "say.READ": ("أقرأ الحروف…", "Reading the letters…"),
    "say.TRACK": ("أتابع الورقة. حرّكها كما تشاء.", "Following the paper. Move it as you like."),
    "say.LOST": ("غابت الورقة عن الصورة.", "The paper is out of the picture."),
    "say.no_grid": ("لم أجد شبكة حروف في هذه الصورة. افتحها في المختبر لترى أين توقفت القراءة.",
                    "No letter grid in this picture. Open it in the lab to see where the reading stopped."),
    "say.no_words": ("قرأت الحروف ولم أجد أي كلمة. هل هذه كلمات هذه الورقة؟",
                     "I read the letters but found no word. Is this the word list of this sheet?"),
    "say.solved": ("وجدت {found} من {all} في {seconds} ثانية.", "Found {found} of {all} in {seconds} seconds."),

    # ---------- the word list ----------
    "words.open": ("فتح ملف كلمات", "Open a word list"),
    "words.edit": ("تعديل الكلمات", "Edit the words"),
    "words.save": ("حفظ الكلمات في ملف", "Save the words to a file"),
    "words.apply": ("اعتماد", "Use these"),
    "words.cancel": ("إلغاء", "Cancel"),
    "words.hint": ("كلمة في كل سطر، كلها عربية أو كلها إنكليزية.", "One word per line, all Arabic or all English."),
    "words.click": ("اضغط لإظهار هذه الكلمة وحدها", "Click to show only this word"),
    "words.files": ("ملفات نصية", "Text files"),
    "words.own": ("قائمة مكتوبة هنا", "Typed here"),
    "words.none": ("لا توجد كلمات بعد. افتح ملفاً أو اكتبها.", "No words yet. Open a file or type them."),
    "words.mixed": ("اكتب الكلمات بلغة واحدة.", "Please use one language for all words."),

    # ---------- the states of the tracker ----------
    "state.SEARCH": ("بحث", "Search"),
    "state.LOCK": ("تثبيت", "Lock"),
    "state.READ": ("قراءة", "Read"),
    "state.TRACK": ("تتبّع", "Track"),
    "state.LOST": ("ضاعت", "Lost"),
    "state.tip": ("حالة المتعقّب: SEARCH، LOCK، READ، TRACK، LOST", "State of the tracker"),

    # ---------- measurements ----------
    "num.speed": ("السرعة", "Speed"),
    "num.update": ("التعرف", "Recognition"),
    "num.draw": ("الرسم", "Drawing"),
    "num.grid": ("الشبكة", "Grid"),
    "num.cell": ("الخلية", "Cell"),
    "num.tilt": ("الميل", "Tilt"),
    "num.error": ("الخطأ", "Error"),
    "num.votes": ("القراءات", "Readings"),
    "num.bent": ("ورقة منحنية", "Bent paper"),

    # ---------- messages ----------
    "msg.saved": ("حُفظت في {path}", "Saved to {path}"),
    "msg.words_found": ("وجدت ملف كلمات بجانب الملف: {name}", "Found a word list next to it: {name}"),
    "msg.camera_failed": ("تعذر فتح الكاميرا. أغلق البرامج التي تستعملها، أو جرّب كاميرا أخرى.",
                          "The camera cannot be opened. Close other programs that use it, or try another camera."),
    "msg.nothing_open": ("افتح أولاً كاميرا أو فيديو في صفحة الحل.", "First open a camera or a video under Solve."),
    "msg.camera_silent": ("الكاميرا مفتوحة لكنها لا ترسل صورة.", "The camera is open but sends no picture."),
    "msg.open_failed": ("تعذر فتح هذا الملف.", "This file cannot be opened."),
    "msg.save_failed": ("تعذر الحفظ في هذا المجلد.", "Cannot save in this folder."),
    "msg.engine_error": ("حدث خطأ غير متوقع، وأُغلق المصدر. التفاصيل في نافذة الأوامر.",
                         "Something went wrong and the source was closed. Details are in the console."),
    "msg.words_failed": ("لا توجد كلمات في هذا الملف.", "There are no words in this file."),
    "msg.unknown_file": ("لا أعرف هذا النوع من الملفات.", "I do not know this kind of file."),

    # ---------- game ----------
    "play.time": ("سباق الوقت", "Clock"),
    "play.machine": ("ضد الآلة", "Machine"),
    "play.calm": ("بهدوء", "Calm"),
    "play.easy": ("سهلة", "Easy"),
    "play.medium": ("متوسطة", "Medium"),
    "play.hard": ("سريعة", "Fast"),
    "play.sheet": ("الورقة", "Sheet"),
    "play.random_ar": ("ورقة عربية عشوائية", "Random Arabic sheet"),
    "play.random_en": ("ورقة إنكليزية عشوائية", "Random English sheet"),
    "play.random": ("ورقة عشوائية", "Random sheet"),
    "play.random.note": ("كلمات عربية جديدة كل مرة", "New English words every time"),
    "play.foreign": ("بالإنكليزية", "In Arabic"),
    "play.foreign.note": ("ورقة عشوائية أيضاً", "A random sheet too"),
    "play.picture": ("صورة ورقة", "Sheet photo"),
    "play.picture.note": ("من جهازك", "From this computer"),
    "play.camera": ("الكاميرا", "Camera"),
    "play.camera.note": ("على ورقتك مباشرة", "Live on your own sheet"),
    "play.from_solve": ("الورقة المفتوحة في صفحة الحل", "The sheet that is open under Solve"),
    "play.reading": ("الآلة تقرأ الورقة لتكون الحكم…", "The machine reads the sheet to be the judge…"),
    "play.unread": ("لم أستطع قراءة الورقة، فلا يمكن اللعب عليها.", "The sheet cannot be read, so it cannot be played."),
    "play.ready": ("الورقة جاهزة", "The sheet is ready"),
    "play.hidden": ("{words} في القائمة", "{words} in the list"),
    "play.how": ("اضغط على أول حرف واسحب حتى آخر حرف.", "Press on the first letter and drag to the last one."),
    "play.how_free": ("اضغط على أول حرف ومرّ على حروف الكلمة واحداً واحداً.",
                      "Press on the first letter and pass over the letters of the word one by one."),
    "play.decoy": ("إن رأيت أن كلمة غير موجودة في الورقة، فاضغط عليها في القائمة.",
                   "If you think a word is not on the sheet, click it in the list."),
    "play.start": ("ابدأ", "Start"),
    "play.pause": ("إيقاف مؤقت", "Pause"),
    "play.go_on": ("متابعة", "Go on"),
    "play.paused": ("توقف مؤقت", "Paused"),
    "play.bring_back": ("أعد الورقة أمام الكاميرا لتتابع اللعب.", "Bring the sheet back to go on."),
    "play.hint": ("تلميح", "Hint"),
    "play.hint_tip": ("يدلّك على الحرف الأول من كلمة، ويكلفك {n} نقطة", "Shows the first letter of a word; costs {n} points"),
    "play.give_up": ("أظهر الحل", "Show the answers"),
    "play.result": ("أظهر النتيجة", "Show the result"),
    "play.look": ("انظر إلى الورقة", "Look at the sheet"),
    "play.again": ("العب من جديد", "Play again"),
    "play.other": ("ورقة أخرى", "Another sheet"),
    "play.how_solved": ("كيف حلّتها الآلة؟", "How did the machine solve it?"),
    "play.score": ("النقاط", "Score"),
    "play.clock": ("الوقت", "Time"),
    "play.you": ("أنت", "You"),
    "play.the_machine": ("الآلة", "Machine"),
    "play.streak": ("{n} متتالية", "{n} in a row"),
    "play.best": ("أفضل وقت: {time}", "Best time: {time}"),
    "play.new_best": ("أفضل وقت لك حتى الآن!", "Your best time so far!"),
    "play.absent_right": ("صحيح، «{word}» ليست في الورقة.", "Right, {word} is not on the sheet."),
    "play.absent_wrong": ("«{word}» موجودة في الورقة. ابحث عنها.", "{word} is on the sheet. Keep looking."),
    "play.machine_took": ("الآلة وجدت: {word}", "The machine found: {word}"),
    "play.end_won": ("وجدتها كلها!", "You found them all!"),
    "play.end_beat": ("غلبت الآلة!", "You beat the machine!"),
    "play.end_lost": ("غلبتك الآلة هذه المرة", "The machine won this time"),
    "play.end_even": ("تعادل مع الآلة", "A draw with the machine"),
    "play.end_shown": ("هذا هو الحل", "These are the answers"),
    "play.hints": ("التلميحات", "Hints"),
    "play.misses": ("أخطاء", "Wrong tries"),
    "play.found_by_you": ("وجدتها أنت", "Found by you"),

    # ---------- making sheets ----------
    "make.words": ("كلمات الورقة", "Words"),
    "make.theme": ("كلمات جاهزة", "Ready lists"),
    "make.theme.vision": ("رؤية حاسوبية", "Computer vision"),
    "make.theme.syria": ("مدن سورية", "Syrian cities"),
    "make.theme.nature": ("طبيعة", "Nature"),
    "make.theme.science": ("علوم", "Science"),
    "make.theme.space": ("فضاء", "Space"),
    "make.theme.coding": ("برمجة", "Programming"),
    "make.title": ("العنوان", "Title"),
    "make.title_text": ("بحث عن الكلمات", "WORD SEARCH"),
    "make.list_text": ("ابحث عن هذه الكلمات", "FIND THESE WORDS"),
    "make.size": ("حجم الشبكة", "Grid size"),
    "make.level": ("اتجاهات الكلمات", "Directions"),
    "make.easy": ("اتجاهان", "2 directions"),
    "make.medium": ("4 اتجاهات", "4 directions"),
    "make.hard": ("8 اتجاهات", "8 directions"),
    "make.free": ("مسار حر: الكلمات تنعطف", "Free path: words may turn"),
    "make.decoy": ("أضف كلمة غير موجودة في الورقة", "Add a word that is not on the sheet"),
    "make.shuffle": ("وزّع من جديد", "Shuffle"),
    "make.png": ("حفظ صورة", "Save as picture"),
    "make.pdf": ("حفظ PDF", "Save as PDF"),
    "make.print": ("طباعة", "Print"),
    "make.play": ("العب بها", "Play it"),
    "make.check": ("تأكد أن الآلة تقرؤها", "Can the machine read it?"),
    "make.checking": ("الآلة تقرأ الورقة…", "The machine is reading the sheet…"),
    "make.letters": ("حروف قرأتها صحيحة", "Letters read right"),
    "make.found": ("كلمات وجدتها", "Words found"),
    "make.decoy_is": ("«{word}» ليست في الورقة عمداً.", "“{word}” is not on the sheet, on purpose."),
    "make.unread": ("لم تتعرف الآلة على الشبكة.", "The machine did not find the grid."),
    "make.no_room": ("الكلمات لا تتسع. كبّر الشبكة أو احذف كلمات.", "The words do not fit. Use a larger grid or fewer words."),
    "make.no_words": ("اكتب كلمة واحدة على الأقل.", "Type at least one word."),
    "make.saved_words": ("ومعها ملف الكلمات {name}", "with the word list {name}"),

    # ---------- settings ----------
    "set.language": ("اللغة", "Language"),
    "set.look": ("المظهر", "Look"),
    "set.light": ("نهاري", "Day"),
    "set.dark": ("ليلي", "Night"),
    "set.on": ("نعم", "On"),
    "set.off": ("لا", "Off"),
    "set.sound": ("أصوات اللعبة", "Sounds of the game"),
    "set.mirror": ("عكس صورة الكاميرا", "Mirror the camera"),
    "set.mirror_text": ("لكاميرا تعرض الصورة كالمرآة.", "For a webcam that shows a mirror image."),
    "set.camera": ("رقم الكاميرا", "Camera number"),
    "set.camera_text": ("0 للكاميرا الأولى. الكاميرا الخارجية غالباً 1.",
                        "0 is the first camera. An external one is usually 1."),
    "set.about_text": ("رؤية حاسوبية كلاسيكية بمكتبتي OpenCV وNumPy فقط، بلا تعلم آلي وبلا قارئ حروف جاهز. "
                       "مكتبة Qt للنوافذ وحدها. خط الواجهات Rubik وخط الأوراق المطبوعة Readex Pro، وكلاهما مفتوح الرخصة.",
                       "Classical computer vision with OpenCV and NumPy only: no machine learning, no ready-made OCR. "
                       "Qt draws the windows and nothing else. The windows are set in Rubik and the printed sheets in "
                       "Readex Pro; both have open licences."),
    "key.pages": ("التنقل بين الصفحات", "Go to a page"),
    "key.space": ("تشغيل وإيقاف", "Play and pause"),
    "key.arrows": ("إطار أو مرحلة إلى الأمام والخلف", "One frame or step on or back"),
    "key.s": ("حفظ لقطة", "Save a snapshot"),
    "key.i": ("فحص اللقطة في المختبر", "Inspect the picture in the lab"),
    "key.n": ("المسار التالي للكلمات", "Next path of the words"),
    "key.r": ("البدء من جديد", "Start again"),
    "key.f": ("ملء الشاشة", "Full screen"),
    "key.esc": ("العودة إلى الرئيسية", "Back to the first page"),

    # ---------- lab ----------
    "lab.picture": ("صورة", "Picture"),
    "lab.picture.note": ("من جهازك", "From this computer"),
    "lab.video": ("إطار من فيديو", "Frame of a video"),
    "lab.video.note": ("تختاره بنفسك", "You choose it"),
    "lab.now": ("اللقطة الحالية", "Current picture"),
    "lab.now.note": ("مما تعرضه صفحة الحل", "What Solve shows now"),
    "lab.export": ("حفظ المراحل", "Save the steps"),
    "lab.exported": ("حُفظت المراحل وصفحة تعرضها في {path}", "The steps and a page that shows them are in {path}"),
    "task.T1": ("تجهيز الصورة", "Preparing the picture"),
    "task.T2": ("إيجاد الشبكة وفردها", "Finding the grid"),
    "task.T3": ("قراءة الحروف والبحث عن الكلمات", "Reading the letters, finding the words"),
    "task.T4": ("التتبع", "Tracking"),
    "task.T5": ("الرسم على الورقة", "Drawing on the paper"),
    "lab.next": ("المرحلة التالية", "Next step"),
    "lab.previous": ("المرحلة السابقة", "Previous step"),
    "lab.run": ("عرض متتابع", "Play the steps"),
    "lab.compare": ("قارن بما قبلها", "Compare with before"),
    "lab.fit": ("الحجم الكامل", "Whole picture"),
    "lab.where": ("في الكود", "In the code"),
    "lab.lecture": ("المحاضرة", "Lecture"),
    "lab.total": ("المجموع {ms} مللي ثانية", "{ms} ms in total"),
    "lab.cell": ("الخلية: الصف {row}، العمود {col}", "Cell: row {row}, column {col}"),
    "lab.cell_hint": ("اضغط على حرف لترى تفاصيل خليته.", "Click a letter to see its cell."),
    "lab.cell_place": ("مركزها في الصورة", "Its middle in the photo"),
    "lab.cell_words": ("في الكلمات", "Part of"),
    "lab.cell_seen": ("كما هي", "As it is"),
    "lab.cell_template": ("القالب", "Template"),
    "lab.cell_parts": ("الجسم والنقاط", "Body and dots"),
    "lab.neighbours": ("الجيران الثمانية", "The 8 neighbours"),
    "lab.stopped": ("توقفت القراءة هنا: لا توجد شبكة حروف منتظمة في الصورة. أظهر الشبكة كاملة وقرّبها قليلاً.",
                    "The reading stops here: there is no regular letter grid in the picture. "
                    "Show the whole grid, a little nearer."),

    "step.input": ("الصورة كما وصلت", "The picture as it arrives"),
    "step.input.text": (
        "هذا كل ما لدى الآلة في البداية: جدول أرقام، ثلاثة لكل بكسل (أزرق وأخضر وأحمر). "
        "لا تعرف بعد أن في الصورة ورقة أو حروفاً.",
        "All that the machine has at the start is a table of numbers, three for every pixel (blue, green, red). "
        "It does not know yet that there is a sheet of paper."),
    "step.gray": ("رمادي، ونسخة صغيرة", "Grey, and a small copy"),
    "step.gray.text": (
        "الحبر أسود، فاللون لا يفيد وتكفي الإضاءة. البحث عن الشبكة يجري على نسخة عرضها 640 بكسل لأنها أسرع، "
        "أما الحروف فتُقرأ لاحقاً من الصورة الكاملة.",
        "The ink is black, so brightness is enough. The grid is searched on a copy that is 640 px wide, because that is "
        "faster. The letters are read later from the full picture."),
    "step.ink": ("عزل الحبر عن الورقة", "Ink and paper"),
    "step.ink.text": (
        "البكسل حبر إذا كان أغمق من جواره بنسبة 8٪ على الأقل. لأنها نسبة وليست فرقاً ثابتاً، تبقى صحيحة في الظل. "
        "قارنها بعتبة أوتسو، وهي عتبة واحدة للصورة كلها، وبالعتبة المتكيفة.",
        "A pixel is ink if it is at least 8 % darker than its surroundings. Because this is a ratio and not a fixed "
        "difference, it still holds in a shadow. Compare it with Otsu, one threshold for the whole picture, and with "
        "the adaptive threshold."),
    "step.quads": ("كل شكل رباعي مرشح", "Every quadrilateral is a candidate"),
    "step.quads.text": (
        "نتتبع حدود كل بقعة حبر، ونبقي الأشكال المحدبة ذات الزوايا الأربع. حافة الورقة شكل رباعي أيضاً وهي أكبر من "
        "الشبكة، ولذلك لا نختار الأكبر.",
        "The outline of every piece of ink is followed, and the convex shapes with four corners are kept. The edge of "
        "the paper is a quadrilateral too, and larger than the grid. So the largest one is not always right."),
    "step.lattice": ("أي مرشح يحوي حروفاً منتظمة؟", "Which one holds regular letters?"),
    "step.lattice.text": (
        "نفرد كل مرشح ونجمع الحبر في كل عمود وكل صف. الشبكة الحقيقية تعطي قمماً متساوية البعد، من 8 إلى 16 قمة في كل "
        "اتجاه. عدد القمم هو عدد الأعمدة والصفوف.",
        "Every candidate is straightened, and the ink of each column and each row is added up. A real grid gives peaks at "
        "equal distances, 8 to 16 in each direction. Their number is the number of columns and rows."),
    "step.corners": ("زوايا أدق من البكسل", "Corners finer than a pixel"),
    "step.corners.text": (
        "الزوايا جاءت من النسخة الصغيرة، فقد تبعد بضعة بكسلات عن مكانها (الأصفر). نبحث حول كل زاوية عن النقطة التي "
        "تلتقي عندها الحافتان (الأخضر).",
        "The corners come from the small copy and can be some pixels off (yellow). Around each one we look for the point "
        "where both edges meet (green)."),
    "step.letters": ("طريق آخر: الحروف نفسها", "Another way: the letters themselves"),
    "step.letters.text": (
        "لم ينجح أي شكل رباعي: قد تكون الورقة منحنية أو إحدى زواياها مخفية. نأخذ مركز كل بقعة حبر بحجم حرف، ونكمل "
        "بهذه النقاط من دون إطار.",
        "No quadrilateral passed: the paper may be bent, or a corner is hidden. We take the middle of every piece of ink "
        "that has the size of a letter, and go on with these points alone."),
    "step.mesh": ("شبكة تنمو من حرف إلى حرف", "A lattice that grows from letter to letter"),
    "step.mesh.text": (
        "نبدأ من حرف في الوسط ونخطو إلى أقرب جار في الجهات الأربع. كل حرف نصل إليه يصحح الخطوة التالية، فتتبع الشبكة "
        "انحناء الورقة. ثم نمرر سطحاً أملس عبر كل الحروف بالمربعات الصغرى.",
        "Starting in the middle, we step to the nearest letter on all four sides. Every letter corrects the next step, so "
        "the lattice follows the bend. Then a smooth surface is fitted through all letters (least squares)."),
    "step.fit": ("مطابقة الشبكة مع الحروف", "Fitting the grid to the letters"),
    "step.fit.text": (
        "حدود الإطار المطبوع لا تنطبق تماماً على الحروف. نعدّل الشبكة بالمربعات الصغرى حتى يقع كل حرف في وسط خليته. "
        "السهم يبين بُعد الحرف عن الوسط، مكبراً 3 مرات.",
        "The printed frame does not lie exactly around the letters. The grid is corrected by least squares until every "
        "letter stands in the middle of its cell. An arrow shows how far a letter is off, 3 times enlarged."),
    "step.straight": ("فرد الورقة", "Straightening the sheet"),
    "step.straight.text": (
        "أربع زوايا هنا وأربع هناك تكفي لحساب مصفوفة الإسقاط H. بها ينتقل كل بكسل إلى شبكة خلاياها مربعة ضلعها 48 "
        "بكسل، ومعكوسها يعيدنا من الشبكة إلى الصورة.",
        "Four corners here and four there are enough for the projection matrix H. It takes every pixel to a grid of square "
        "cells, 48 px each; its inverse leads back to the photo."),
    "step.boxes": ("ما هو حرف وما هو خط", "Letters, not lines"),
    "step.boxes.text": (
        "نقسم على إضاءة الورقة فيزول الظل. ثم نستبعد بقايا الإطار وخطوط الخلايا (الأحمر)، ونحيط كل حرف مع نقاطه "
        "بصندوق (الأخضر).",
        "Dividing by the brightness of the paper removes the shadow. Pieces of the frame and of cell lines are left out "
        "(red), and every letter gets a box, dots included (green)."),
    "step.cells": ("كل خلية تصبح شعاعاً", "Every cell becomes a vector"),
    "step.cells.text": (
        "نوسّط كل حرف ونصغره إلى 32×32 بكسل، ثم نطرح المتوسط ونجعل طول الشعاع 1. بعدها يصير التشابه بين صورتين مجرد "
        "جداء سلمي. 25 إزاحة صغيرة تعوض خطأ التوسيط.",
        "Every letter is centred and shrunk to 32×32 px. Then the mean is removed and the length is made 1: now the "
        "similarity of two pictures is just a dot product. 25 small shifts make up for a centre that is not exact."),
    "step.turn": ("أين أعلى الورقة؟", "Which way is up?"),
    "step.turn.text": (
        "قد تكون الورقة مقلوبة أو مدارة. نقرؤها بأكثر من اتجاه، والاتجاه الصحيح هو الذي تظهر فيه الكلمات. وحين تثبت "
        "الكلمات الاتجاه لا نقرأ الباقي (المعتم).",
        "The sheet may be turned. It is read in several rotations, and the right one is where the words appear. Once "
        "words prove it, the others are not read (dark)."),
    "step.match": ("قراءة الحروف بالمطابقة", "Reading with templates"),
    "step.match.text": (
        "للورقة خط واحد وحجم واحد. نجرب 160 نمطاً على الورقة كلها، ونبقي أفضل 3، ونعطي كل خلية الحرف الأعلى ارتباطاً. "
        "كلما اشتد البرتقالي قلّ الفارق بين المرشحين الأول والثاني.",
        "A sheet has one font and one size. 160 styles are tried on all cells and the best 3 are kept. Each cell gets "
        "the letter that correlates best. The stronger the orange, the closer the second letter."),
    "step.match_arabic": ("قراءة الحروف العربية", "Reading Arabic letters"),
    "step.match_arabic.text": (
        "نفصل جسم الحرف عن نقاطه. الجسم يحدد المجموعة، مثل ب ت ث ن ي، وعدد النقاط ومكانها يحددان الحرف، والصورة "
        "الرمادية تحسم الباقي. كلما اشتد البرتقالي قلّ الفارق بين المرشحين الأول والثاني.",
        "The body of a letter is separated from its dots. The body gives the group, such as ب ت ث ن ي; the number and place "
        "of the dots give the letter; the grey picture settles the rest. The stronger the orange, the smaller the lead "
        "over the second candidate."),
    "step.search": ("البحث عن الكلمات", "Searching the words"),
    "step.search.text": (
        "من كل خلية نمشي في 8 اتجاهات. نبحث أولاً عن التطابق التام، ثم نتسامح قليلاً مع الكلمات التي لم توجد: يُقبل حرف "
        "بديل إذا كانت درجته قريبة جداً من الأول.",
        "From every cell we walk in 8 directions. Exact matches come first. Only words that are still missing get some "
        "tolerance: another letter counts if it scored almost as well as the best one."),
    "step.free_path": ("البحث في المسارات الحرة", "Searching winding paths"),
    "step.free_path.text": (
        "الكلمة هنا تنعطف بين الجيران الثمانية. شجرة Trie توقف كل طريق لا تبدأ به أي كلمة، والتراجع (Backtracking) يجرب "
        "بقية الطرق.",
        "Here a word may turn to any of the 8 neighbours. A trie stops every way that is not the beginning of a word, and "
        "backtracking tries the others."),
    "step.track": ("التتبع والتصويت", "Tracking and voting"),
    "step.track.text": (
        "في الفيديو لا نعيد كل ما سبق مع كل إطار. نتابع نقاطاً على الورقة بالتدفق الضوئي (لوكاس وكاناد)، وRANSAC "
        "يستبعد الشاذ منها. وتُجمع حتى 15 قراءة لكل حرف، فلا يحسم إطار سيئ وحده.",
        "In a video all this is not repeated for every frame. Points on the paper are followed by optical flow "
        "(Lucas–Kanade), and RANSAC leaves out the wrong ones. Up to 15 readings of each letter are added up, so one bad "
        "frame decides nothing."),
    "step.layer": ("الرسم على ورقة مستوية", "Drawing on a flat sheet"),
    "step.layer.text": (
        "نرسم الخطوط مرة واحدة على طبقة شفافة بإحداثيات الشبكة، وليس على الصورة. كل خط يمر بمراكز خلاياه، وحيث يتقاطع "
        "خطان نأخذ اللون الواقع بينهما، فيبقى الحرف واضحاً. ولا نعيد الرسم إلا إذا تغيرت النتائج.",
        "The lines are drawn once, on a transparent layer in grid coordinates and not on the photo. Each line runs through "
        "the middles of its cells. Where two lines cross, the colour between both is taken, so the letter stays clear. "
        "They are drawn again only when the results change."),
    "step.project": ("إسقاط الرسم على الورقة", "Projecting onto the paper"),
    "step.project.text": (
        "معكوس H ينقل طبقة الحبر إلى مكان الورقة، ثم نضرب الصورة بالحبر: الصورة × الحبر ÷ 255. الورق الأبيض يأخذ لون الحبر "
        "والحرف الأسود يبقى أسود، كقلم التظليل الحقيقي. وفي الظل نفتّح الورق تحت الحبر أولاً. حرّك الفاصل لترى قبل وبعد.",
        "The inverse of H takes the ink to the place of the paper, and the photo is multiplied by it: photo × ink / 255. "
        "White paper takes the colour, a black letter stays black, as with a real highlighter. In the shade the paper "
        "under the ink is made brighter first."),

    # names of the pictures of a step
    "view.photo": ("الصورة", "Photo"), "view.small": ("المصغرة", "Small copy"), "view.full": ("الكاملة", "Full size"),
    "view.ratio": ("نسبة الحبر", "Ink ratio"), "view.otsu": ("أوتسو", "Otsu"), "view.adaptive": ("المتكيفة", "Adaptive"),
    "view.candidates": ("المرشحون", "Candidates"), "view.contours": ("كل الحدود", "All contours"),
    "view.zoomed": ("مكبرة", "Enlarged"), "view.on_photo": ("على الصورة", "On the photo"),
    "view.points": ("مراكز الحروف", "Letter centres"), "view.after": ("بعد", "After"), "view.before": ("قبل", "Before"),
    "view.straightened": ("الورقة المفرودة", "Straightened"),
    "view.cells_on_photo": ("الخلايا على الصورة", "Cells on the photo"),
    "view.boxes": ("الصناديق", "Boxes"), "view.darkness": ("شدة الحبر", "Darkness"), "view.vectors": ("الخلايا", "Cells"),
    "view.rotations": ("الاتجاهات", "Rotations"), "view.confidence": ("مواضع الشك", "Doubt"),
    "view.read_letters": ("الحروف", "Letters"), "view.words": ("الكلمات", "Words"),
    "view.flow_points": ("نقاط التتبع", "Tracked points"), "view.votes": ("القراءات", "Readings"),
    "view.layer": ("الطبقة", "Layer"), "view.ink_mask": ("مكان الحبر", "Where ink is"),
    "view.result": ("النتيجة", "Result"), "view.projected": ("الحبر وحده", "Only the ink"),

    # numbers of a step
    "fact.size": ("الأبعاد", "Size"), "fact.numbers": ("عدد الأرقام", "Numbers"),
    "fact.brightness": ("السطوع الوسطي", "Mean brightness"), "fact.contrast": ("التباين", "Contrast"),
    "fact.small_size": ("أبعاد النسخة", "Size of the copy"), "fact.scale": ("نسبة التصغير", "Scale"),
    "fact.pixels_left": ("ما بقي من البكسلات", "Pixels left"),
    "fact.rule": ("شرط الحبر، من سطوع الجوار", "Ink: of the light around"), "fact.ink_ratio": ("حبر بالنسبة", "Ink by ratio"),
    "fact.ink_otsu": ("حبر بأوتسو", "Ink by Otsu"), "fact.ink_adaptive": ("حبر بالمتكيفة", "Ink by adaptive"),
    "fact.contours": ("عدد الحدود", "Contours"), "fact.quads": ("الأشكال الرباعية الكبيرة", "Large quadrilaterals"),
    "fact.tested": ("مرشحون فُحصوا", "Tested"), "fact.passed": ("نجح منهم", "Passed"),
    "fact.winner": ("المختار", "Chosen"), "fact.grid_size": ("صفوف × أعمدة", "Rows × columns"),
    "fact.shift_mean": ("متوسط التصحيح", "Mean correction"), "fact.shift_max": ("أكبر تصحيح", "Largest correction"),
    "fact.points": ("نقاط بحجم حرف", "Letter-sized points"), "fact.needed": ("المطلوب", "Needed"),
    "fact.degree": ("درجة السطح", "Degree of the surface"), "fact.coefficients": ("معاملاته", "Its coefficients"),
    "fact.offset_before": ("البعد الوسطي قبل", "Mean offset before"),
    "fact.offset_after": ("البعد الوسطي بعد", "Mean offset after"),
    "fact.bend": ("أكبر انحناء", "Largest bend"), "fact.cell_px": ("ضلع الخلية في الصورة", "Cell in the photo"),
    "fact.tilt": ("ميل تقريبي", "Tilt, roughly"), "fact.matrix": ("مصفوفة الإسقاط H", "Projection matrix H"),
    "fact.letters": ("خلايا فيها حرف", "Cells with a letter"),
    "fact.lines": ("مساحة الخطوط المستبعدة", "Area of lines left out"), "fact.cells": ("عدد الخلايا", "Cells"),
    "fact.vector": ("طول الشعاع", "Length of a vector"), "fact.shifts": ("الإزاحات", "Shifts"),
    "fact.turn": ("الدوران المختار", "Chosen rotation"), "fact.rotations_read": ("اتجاهات قُرئت", "Rotations read"),
    "fact.words_there": ("كلمات ظهرت فيه", "Words found there"), "fact.templates": ("القوالب", "Templates"),
    "fact.styles": ("أنماط جُربت", "Styles tried"), "fact.best_style": ("أفضل نمط", "Best style"),
    "fact.mean_score": ("متوسط الدرجات", "Mean score"), "fact.doubtful": ("خلايا متقاربة جداً", "Very close calls"),
    "fact.found": ("كلمات وُجدت", "Words found"), "fact.with_doubt": ("وُجدت مع شك", "Found with doubt"),
    "fact.missing": ("لم توجد", "Not found"), "fact.flow_points": ("نقاط متابَعة", "Followed points"),
    "fact.error": ("خطأ الإسقاط", "Reprojection error"), "fact.votes": ("قراءات كل حرف", "Readings per letter"),
    "fact.detections": ("إطارات فيها كشف كامل", "Frames with full detection"),
    "fact.layer_size": ("أبعاد الطبقة", "Size of the layer"), "fact.strokes": ("خطوط رُسمت", "Lines drawn"),
    "fact.line_width": ("عرض الخط، بالخلايا", "Line width, in cells"),
    "fact.covered_area": ("مساحة الرسم من الصورة", "Drawn area of the photo"), "fact.total": ("زمن الحل كله", "Whole solution"),
}
