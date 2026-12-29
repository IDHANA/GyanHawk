"""Generate realistic typed English and Telugu sample study-note PDFs.

Uses PyMuPDF with Windows' Nirmala UI Unicode font (or a fallback font passed
via --font) so Telugu text is stored as genuine selectable Unicode and can be
cleanly extracted by PyMuPDF.
"""

from __future__ import annotations

import argparse
import html
import shutil
import subprocess
import tempfile
from pathlib import Path

import pymupdf as fitz  # PyMuPDF

DEFAULT_SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_notes"

CANDIDATE_TELUGU_FONTS = [
    r"C:\Windows\Fonts\Nirmala.ttc",
    r"C:\Windows\Fonts\gautami.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansTelugu-Regular.ttf",
    "/usr/share/fonts/truetype/lohit-telugu/Lohit-Telugu.ttf",
]

CANDIDATE_BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    shutil.which("msedge"),
    shutil.which("google-chrome"),
    shutil.which("chromium"),
]

ENGLISH_NOTES: list[tuple[str, str]] = [
    (
        "Unit 1: Operating Systems — Processes and Threads",
        """1.1 What is a Process?
A process is a program in execution. When an executable file is loaded from disk into main memory (RAM), the operating system creates a Process Control Block (PCB) to manage it. The PCB stores the process ID (PID), program counter, CPU registers, memory allocation tables, scheduling priority, and open file descriptors.

Each process has its own isolated virtual address space divided into four main regions: the text segment (compiled instructions), the data segment (global and static variables), the heap (dynamically allocated memory), and the stack (function call frames and local variables).

1.2 Threads and Concurrency
A thread is the smallest unit of CPU execution inside a process. Multiple threads within the same process share the code segment, data segment, heap, and open files, while each thread keeps its own private stack, program counter, and register set. Because threads share memory, context switching between threads is significantly faster than switching between separate processes, which lowers overhead in responsive applications like web servers and browsers.

1.3 Process States
During its lifetime, a process moves through five standard states: New (being created), Ready (waiting in the queue for CPU assignment), Running (instructions executing on a CPU core), Waiting/Blocked (paused for an I/O event or signal), and Terminated (finished execution and releasing resources).""",
    ),
    (
        "Unit 2: CPU Scheduling Algorithms",
        """2.1 First-Come, First-Served (FCFS)
FCFS is the simplest non-preemptive CPU scheduling algorithm. Processes execute strictly in the order they arrive in the ready queue. Although easy to implement using a FIFO queue, FCFS suffers from the convoy effect: if a long CPU-bound process arrives before several short processes, average waiting time becomes very high.

2.2 Shortest Job First (SJF)
SJF selects the process with the smallest predicted next CPU burst time. SJF is provably optimal for minimizing average waiting time among non-preemptive algorithms, and its preemptive variant is called Shortest Remaining Time First (SRTF). The practical drawback is that exact future CPU burst durations are unknown and must be estimated using exponential averaging. Starvation can occur for long jobs if short jobs keep arriving continuously.

2.3 Round Robin (RR)
Round Robin is designed for time-sharing systems. Each process receives a fixed time quantum (typically 10 to 100 milliseconds). If the process does not finish within its quantum, the timer interrupt preempts it and moves it to the tail of the ready queue. If the quantum is too large, RR degrades into FCFS; if too small, context-switch overhead dominates CPU time.

2.4 Priority Scheduling and Aging
Priority scheduling assigns a numerical priority to each process and executes the highest-priority ready process. To prevent indefinite blocking (starvation) of low-priority processes, operating systems use aging, which gradually increases the priority of processes that wait in the queue for a long time.""",
    ),
    (
        "Unit 3: Deadlocks and Prevention",
        """3.1 Four Necessary Conditions for Deadlock (Coffman Conditions)
A deadlock occurs when a set of processes are permanently blocked waiting for resources held by each other. All four Coffman conditions must hold simultaneously for a deadlock to occur:
- Mutual Exclusion: At least one resource must be held in a non-sharable mode.
- Hold and Wait: A process holds at least one resource while waiting to acquire additional resources held by other processes.
- No Preemption: Resources cannot be forcibly taken away; they must be released voluntarily.
- Circular Wait: A closed cycle of processes exists where P0 waits for P1, P1 waits for P2, and Pn waits for P0.

3.2 Banker's Algorithm
Dijkstra's Banker's Algorithm is a deadlock avoidance technique. Before granting a resource request, the OS checks whether the resulting allocation keeps the system in a safe state—meaning there exists at least one safe sequence in which every process can obtain its maximum declared need, finish execution, and release all held resources.

3.3 Recovery Methods
When deadlock detection finds a cycle in the resource allocation graph, the OS recovers either by aborting deadlocked processes (all at once or one by one based on lowest priority) or by preempting resources and rolling the victim process back to an earlier checkpoint.""",
    ),
    (
        "Unit 4: Virtual Memory and Paging",
        """4.1 Paging Basics
Paging eliminates the need for contiguous physical memory allocation. Physical memory is divided into fixed-size blocks called frames, and a process's logical address space is divided into equal-sized blocks called pages. A page table maps each logical page number to a physical frame number. Address translation combines the frame number with the page offset.

4.2 Translation Lookaside Buffer (TLB)
Because accessing the page table stored in RAM adds an extra memory lookup per instruction, modern CPUs include a fast associative hardware cache called the Translation Lookaside Buffer (TLB). When a page entry is found in the TLB (a TLB hit), address translation finishes in nanoseconds without reading the page table in RAM.

4.3 Page Replacement and Thrashing
When a required page is not in physical memory, a page fault occurs and the OS loads it from disk swap space. Common page replacement algorithms include LRU (Least Recently Used), FIFO, and Optimal (Belady's algorithm). Belady's anomaly is the counterintuitive phenomenon where increasing the number of physical frames in FIFO can actually increase the number of page faults. Thrashing happens when processes do not have enough frames and spend more time swapping pages between RAM and disk than executing useful instructions.""",
    ),
    (
        "Unit 5: Photosynthesis and Cellular Respiration",
        """5.1 Light-Dependent Reactions of Photosynthesis
Photosynthesis takes place inside chloroplasts of plant cells. In the thylakoid membranes, chlorophyll absorbs sunlight to split water molecules (photolysis), releasing oxygen gas (O2) as a byproduct and generating ATP and NADPH. The overall chemical equation is:
6 CO2 + 6 H2O + light energy -> C6H12O6 + 6 O2.

5.2 Calvin Cycle (Light-Independent Reactions)
In the stroma of the chloroplast, the Calvin cycle uses ATP and NADPH from the light reactions to fix atmospheric carbon dioxide (CO2) into glucose (C6H12O6). The key enzyme catalyzing carbon fixation is RuBisCO (ribulose-1,5-bisphosphate carboxylase/oxygenase).

5.3 Cellular Respiration
Cellular respiration breaks down glucose to produce usable energy (ATP) in three main stages:
- Glycolysis occurs in the cytoplasm, splitting one glucose molecule into two pyruvate molecules with a net gain of 2 ATP and 2 NADH.
- The Krebs Cycle (Citric Acid Cycle) occurs in the mitochondrial matrix, generating CO2, NADH, FADH2, and 2 ATP.
- Oxidative Phosphorylation (Electron Transport Chain) occurs across the inner mitochondrial membrane and generates roughly 28 to 32 ATP using oxygen as the final electron acceptor.""",
    ),
]

TELUGU_NOTES: list[tuple[str, str]] = [
    (
        "అధ్యాయం 1: కిరణజన్య సంయోగక్రియ (Photosynthesis)",
        """కిరణజన్య సంయోగక్రియ అనేది ఆకుపచ్చని మొక్కలు సూర్యకాంతి సహాయంతో తమ ఆహారాన్ని స్వయంగా తయారు చేసుకునే జీవ రసాయనిక ప్రక్రియ. ఈ ప్రక్రియ మొక్కల ఆకులలో ఉండే క్లోరోప్లాస్ట్ (Chloroplast) అనే కణాంగంలో జరుగుతుంది.

కాంతి చర్యలు (Light Reactions):
క్లోరోప్లాస్ట్‌లోని థైలకాయిడ్ పొరలలో ఉన్న క్లోరోఫిల్ సూర్యకాంతిని శోషించుకుంటుంది. ఈ శక్తి ద్వారా నీటి అణువులు విచ్ఛిన్నమై ఆక్సిజన్ (O2) వాయువు విడుదల అవుతుంది. దీనితో పాటు ATP మరియు NADPH అనే శక్తి అణువులు ఉత్పత్తి అవుతాయి.

కాల్విన్ చక్రం (Calvin Cycle):
క్లోరోప్లాస్ట్‌లోని స్ట్రోమా భాగంలో కాల్విన్ చక్రం జరుగుతుంది. ఇందులో వాతావరణంలోని కార్బన్ డయాక్సైడ్ (CO2) ను ATP మరియు NADPH సహాయంతో గ్లూకోజ్ (C6H12O6) గా మారుస్తారు. ఈ ప్రక్రియకు RuBisCO అనే ఎంజైమ్ అత్యంత కీలకం.

సమగ్ర రసాయన సమీకరణం:
6 CO2 + 6 H2O + సూర్యకాంతి -> C6H12O6 + 6 O2.""",
    ),
    (
        "అధ్యాయం 2: ఆపరేటింగ్ సిస్టమ్ — షెడ్యూలింగ్ మరియు డెడ్‌లాక్",
        """CPU షెడ్యూలింగ్ అనేది సిద్ధంగా ఉన్న (Ready Queue) ప్రక్రియలలో ఏ ప్రక్రియకు CPU సమయాన్ని కేటాయించాలో నిర్ణయించే పద్ధతి.

రౌండ్ రాబిన్ (Round Robin):
టైమ్-షేరింగ్ సిస్టమ్స్ కోసం రౌండ్ రాబిన్ అల్గారిథమ్‌ను ఉపయోగిస్తారు. ప్రతి ప్రక్రియకు నిర్ణీత సమయ భాగం (Time Quantum) ఇస్తారు, సాధారణంగా 10 నుండి 100 మిల్లీసెకన్లు. ఆ సమయం ముగియగానే ఆ ప్రక్రియను ఆపి క్యూ చివరికి పంపుతారు.

డెడ్‌లాక్ (Deadlock):
రెండు లేదా అంతకంటే ఎక్కువ ప్రక్రియలు ఒకదాని వద్ద ఉన్న వనరుల కోసం శాశ్వతంగా ఎదురుచూస్తూ నిలిచిపోవడాన్ని డెడ్‌లాక్ అంటారు. డెడ్‌లాక్ జరగడానికి నాలుగు కాఫ్‌మన్ షరతులు (Coffman Conditions) ఒకేసారి వర్తించాలి:
1. Mutual Exclusion (పరస్పర మినహాయింపు)
2. Hold and Wait (పట్టుకుని వేచి ఉండటం)
3. No Preemption (బలవంతంగా తీసుకోలేకపోవడం)
4. Circular Wait (వృత్తాకార నిరీక్షణ)

డెడ్‌లాక్ నివారణ కోసం డిజ్‌క్స్ట్రా రూపొందించిన బ్యాంకర్స్ అల్గారిథమ్ (Banker's Algorithm) ఉపయోగిస్తారు.""",
    ),
    (
        "అధ్యాయం 3: భారత రాజ్యాంగం మరియు ప్రాథమిక హక్కులు",
        """భారత రాజ్యాంగాన్ని రూపొందించిన రాజ్యాంగ పరిషత్ ముసాయిదా కమిటీకి డాక్టర్ బి.ఆర్. అంబేద్కర్ అధ్యక్షులుగా వ్యవహరించారు. భారత రాజ్యాంగం 1949 నవంబర్ 26న ఆమోదించబడి, 1950 జనవరి 26 నుండి అమలులోకి వచ్చింది. ప్రతి సంవత్సరం జనవరి 26న గణతంత్ర దినోత్సవాన్ని జరుపుకుంటాము.

ప్రాథమిక హక్కులు (Fundamental Rights):
భారత రాజ్యాంగంలోని మూడవ భాగంలో (Part III, ఆర్టికల్ 12 నుండి 35 వరకు) పౌరులకు ఆరు ప్రధాన ప్రాథమిక హక్కులు కల్పించబడ్డాయి:
1. సమానత్వపు హక్కు (ఆర్టికల్ 14–18)
2. స్వాతంత్ర్యపు హక్కు (ఆర్టికల్ 19–22)
3. దోపిడీకి వ్యతిరేకంగా హక్కు (ఆర్టికల్ 23–24)
4. మత స్వాతంత్ర్యపు హక్కు (ఆర్టికల్ 25–28)
5. సాంస్కృతిక మరియు విద్యా హక్కులు (ఆర్టికల్ 29–30)
6. రాజ్యాంగ పరిహార హక్కు (ఆర్టికల్ 32) — దీనిని డాక్టర్ అంబేద్కర్ రాజ్యాంగానికి 'హృదయం మరియు ఆత్మ' అని అభివర్ణించారు.

1978లోని 44వ రాజ్యాంగ సవరణ ద్వారా ఆస్తి హక్కును ప్రాథమిక హక్కుల జాబితా నుండి తొలగించి, ఆర్టికల్ 300A కింద చట్టబద్ధమైన హక్కుగా మార్చారు.""",
    ),
    (
        "అధ్యాయం 4: డేటా స్ట్రక్చర్స్ — స్టాక్, క్యూ మరియు బైనరీ సెర్చ్",
        """స్టాక్ (Stack):
స్టాక్ అనేది LIFO (Last In, First Out) సూత్రంపై పనిచేసే లీనియర్ డేటా స్ట్రక్చర్. అంటే చివరిగా చేర్చిన అంశం మొదటగా బయటకు వస్తుంది. Push (చేర్చడం) మరియు Pop (తొలగించడం) ఆపరేషన్లకు O(1) సమయం పడుతుంది. ఫంక్షన్ కాల్స్ మరియు Undo ఫీచర్లలో స్టాక్‌ను ఉపయోగిస్తారు.

క్యూ (Queue):
క్యూ అనేది FIFO (First In, First Out) సూత్రంపై పనిచేస్తుంది. ముందుగా వచ్చిన అంశం ముందుగా సేవ పొందుతుంది. Enqueue మరియు Dequeue ఆపరేషన్లకు O(1) సమయం పడుతుంది. ప్రింటర్ జాబ్స్ మరియు CPU షెడ్యూలింగ్‌లో క్యూ వాడతారు.

బైనరీ సెర్చ్ (Binary Search):
బైనరీ సెర్చ్ అనేది క్రమబద్ధమైన (Sorted) అర్రేలో ఒక మూలకాన్ని వేగంగా కనుగొనే అల్గారిథమ్. ప్రతి దశలో శోధన పరిధిని సగానికి తగ్గిస్తుంది. దీని సమయ సంక్లిష్టత (Time Complexity) O(log n), మరియు స్థల సంక్లిష్టత O(1). అర్రే క్రమంలో లేకపోతే బైనరీ సెర్చ్ పనిచేయదు.""",
    ),
]


def _find_telugu_font(explicit: str | None) -> str | None:
    if explicit and Path(explicit).exists():
        return explicit
    for candidate in CANDIDATE_TELUGU_FONTS:
        if Path(candidate).exists():
            return candidate
    return None


def _build_english_pdf(out_path: Path) -> None:
    doc = fitz.open()
    for title, body in ENGLISH_NOTES:
        page = doc.new_page(width=595, height=842)  # A4
        title_rect = fitz.Rect(50, 48, 545, 92)
        page.insert_textbox(
            title_rect,
            title,
            fontsize=15,
            fontname="hebo",
            color=(0.12, 0.23, 0.37),
        )
        page.draw_line((50, 88), (545, 88), color=(0.17, 0.35, 0.46), width=1.2)
        body_rect = fitz.Rect(50, 108, 545, 790)
        page.insert_textbox(
            body_rect,
            body,
            fontsize=11.5,
            fontname="helv",
            lineheight=1.4,
            color=(0.12, 0.12, 0.12),
        )
        footer_rect = fitz.Rect(50, 800, 545, 825)
        page.insert_textbox(
            footer_rect,
            f"English Study Notes — Page {len(doc)}",
            fontsize=9,
            fontname="helv",
            color=(0.45, 0.45, 0.45),
        )
    doc.save(str(out_path), deflate=True)
    doc.close()


def _find_browser() -> str | None:
    for candidate in CANDIDATE_BROWSERS:
        if candidate and Path(candidate).exists():
            return str(candidate)
    return None


def _build_telugu_pdf(out_path: Path, font_path: str | None) -> None:
    """Render genuine selectable Unicode Telugu PDF via headless Edge/Chrome (best shaping + ToUnicode)."""
    browser = _find_browser()
    if browser:
        pages_html = []
        for idx, (title, body) in enumerate(TELUGU_NOTES, start=1):
            paras = "".join(
                f"<p>{html.escape(line)}</p>"
                for line in body.splitlines()
                if line.strip()
            )
            page_break = "page-break-after: always;" if idx < len(TELUGU_NOTES) else ""
            pages_html.append(
                f'<section class="page" style="{page_break}">'
                f"<h1>{html.escape(title)}</h1>"
                f"{paras}"
                f'<footer>Telugu Study Notes — Page {idx}</footer>'
                f"</section>"
            )

        doc_html = (
            "<!DOCTYPE html><html lang='te'><head><meta charset='utf-8'><style>"
            "@page { size: A4; margin: 18mm 18mm 18mm 18mm; }"
            "body { font-family: 'Nirmala UI', 'Noto Sans Telugu', sans-serif; color: #1f1f1f; margin: 0; }"
            ".page { position: relative; min-height: 255mm; box-sizing: border-box; padding-bottom: 14mm; }"
            "h1 { font-size: 15pt; color: #1f3b5e; border-bottom: 1.5pt solid #2b5975; "
            "     padding-bottom: 6pt; margin: 0 0 14pt 0; }"
            "p { font-size: 11.2pt; line-height: 1.65; margin: 0 0 10pt 0; }"
            "footer { position: absolute; bottom: 0; left: 0; right: 0; font-size: 9pt; color: #737373; }"
            "</style></head><body>"
            + "".join(pages_html)
            + "</body></html>"
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            html_path = Path(tmp_dir) / "telugu_notes.html"
            html_path.write_text(doc_html, encoding="utf-8")
            subprocess.run(
                [
                    browser,
                    "--headless=new",
                    "--disable-gpu",
                    "--no-first-run",
                    "--no-pdf-header-footer",
                    f"--user-data-dir={Path(tmp_dir) / 'profile'}",
                    f"--print-to-pdf={out_path}",
                    html_path.as_uri(),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=60,
            )
        return

    if font_path is None:
        raise FileNotFoundError(
            "No headless browser (Edge/Chrome) or Telugu font found."
        )
    doc = fitz.open()
    for page_idx, (title, body) in enumerate(TELUGU_NOTES, start=1):
        page = doc.new_page(width=595, height=842)
        page.insert_font(fontname="te_font", fontfile=font_path)
        page.insert_textbox(fitz.Rect(50, 48, 545, 98), title, fontsize=14, fontname="te_font")
        page.insert_textbox(fitz.Rect(50, 114, 545, 790), body, fontsize=11.5, fontname="te_font")
        page.insert_textbox(fitz.Rect(50, 800, 545, 825), f"Telugu Study Notes — Page {page_idx}", fontsize=9)
    doc.save(str(out_path), deflate=True)
    doc.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Create sample English and Telugu study PDFs.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_SAMPLE_DIR)
    parser.add_argument("--font", type=str, default=None, help="Path to a Telugu TTF/TTC font.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    en_pdf = args.out_dir / "english_cs_bio_notes.pdf"
    _build_english_pdf(en_pdf)
    print(f"Created {en_pdf} ({len(ENGLISH_NOTES)} pages)")

    font_path = _find_telugu_font(args.font)
    te_pdf = args.out_dir / "telugu_study_notes.pdf"
    _build_telugu_pdf(te_pdf, font_path)
    print(f"Created {te_pdf} ({len(TELUGU_NOTES)} pages)")


if __name__ == "__main__":
    main()
