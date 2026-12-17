// =============================================================================
// Giao diện Web Offline A4I NovaFlare v2.1 (0 CDN, +0.000B Tham Số)
// - Hạng mục 1: Tab 1 từ trên xuống (Unified Dropzone Ctrl+V/File -> 1 Câu / Nhiều Câu)
// - Hạng mục 2: Format công thức toán sạch (0 CDN: R_eff, T_B, 10^-4, η, ≈, μs, Ω)
// - Hạng mục 3: Hỗ trợ đầy đủ Chọn 1 đáp án / Chọn nhiều đáp án / Đúng-Sai + thanh xác suất
// - Hạng mục 4: Vòng phản hồi Lưu kinh nghiệm từ khóa / Đánh dấu sai (/api/feedback)
// - Hạng mục 5: Nền Sáng dịu mắt mặc định (WCAG AAA) + nút Sáng/Tối & A-/A+ (localStorage)
// =============================================================================

const questionInput = document.getElementById("questionInput");
const ghostBackdrop = document.getElementById("ghostBackdrop");
const suggestDropdown = document.getElementById("suggestDropdown");
const tabHintTag = document.getElementById("tabHintTag");

const optInputs = {
  A: document.getElementById("optA"),
  B: document.getElementById("optB"),
  C: document.getElementById("optC"),
  D: document.getElementById("optD"),
};
const optWraps = {
  A: document.getElementById("optWrapA"),
  B: document.getElementById("optWrapB"),
  C: document.getElementById("optWrapC"),
  D: document.getElementById("optWrapD"),
};

const ROUTER_LABELS = {
  NEGATIVE_ELIMINATION: "Phủ định / Loại trừ (+3.0 guard)",
  COMPARISON_PROTOCOL: "So sánh đa giao thức",
  TROUBLESHOOT_SCENARIO: "Chẩn đoán sự cố OT",
  CALCULATION_FORMULA: "Công thức & Số liệu",
  FACTUAL_SPEC: "Tra cứu thông số chuẩn",
};

const QMODE_LABELS = {
  auto: "Tự động",
  single_choice: "1 đáp án",
  multi_choice: "Nhiều đáp án",
  true_false: "Đúng / Sai",
};

const DEMO_QUESTIONS = {
  troubleshoot: {
    mode: "single_choice",
    question:
      "Máy chủ SCADA tại địa chỉ 192.168.20.15 (VLAN 20) không thể kết nối Modbus TCP tới PLC tại địa chỉ 192.168.10.25 (VLAN 10) và báo lỗi Connection Timed Out, mặc dù một màn hình HMI cục bộ có IP 192.168.10.50 vẫn ping và đọc dữ liệu từ PLC này bình thường. Giả sử ACL trên Switch Layer 3 đã mở cổng hợp lệ, nguyên nhân nào dưới đây là phù hợp nhất?",
    options: {
      A: "Cáp Ethernet nối từ PLC vào Switch bị đứt hoàn toàn ở lớp vật lý.",
      B: "PLC chưa được cấu hình đúng Default Gateway (192.168.10.1) để định tuyến phản hồi sang VLAN 20.",
      C: "Màn hình HMI đang chiếm quyền giao thức CSMA/CD làm tê liệt toàn bộ cổng TCP 502.",
      D: "Modbus TCP không hỗ trợ truyền qua thiết bị định tuyến Lớp 3 (Router / Switch Layer 3).",
    },
  },
  compare: {
    mode: "single_choice",
    question:
      "So sánh cơ chế truy nhập bus giữa INTERBUS và CAN: khẳng định nào sau đây là chính xác nhất?",
    options: {
      A: "INTERBUS dùng CSMA/CD giống Ethernet, còn CAN dùng Token Passing giữa các nút.",
      B: "INTERBUS kết hợp Master/Slave + TDMA qua khung tổng (Summation Frame) trên mạch vòng tích cực, còn CAN dùng CSMA/CA phân xử không phá hủy theo mức ưu tiên ID.",
      C: "Cả INTERBUS và CAN đều sử dụng Master/Slave thuần túy theo cơ chế hỏi tuần tự như Modbus RTU.",
      D: "INTERBUS dùng CSMA/CA phân xử theo địa chỉ MAC 6 byte, còn CAN dùng khung tổng chạy qua thanh ghi dịch.",
    },
  },
  negation: {
    mode: "single_choice",
    question: "Phát biểu nào sau đây là KHÔNG ĐÚNG về chuẩn truyền dẫn RS-485?",
    options: {
      A: "Sử dụng tín hiệu điện áp chênh lệch đối xứng giữa hai dây dẫn A và B, hỗ trợ chế độ trở kháng cao (tri-state).",
      B: "Cho phép ghép nối tối đa 32 tải đơn vị (32 UL) trong một đoạn mạng mà không cần bộ lặp.",
      C: "Điện trở kết thúc tiêu chuẩn mắc ở mỗi đầu đường dây là 120 Ω (tương đương tải song song 60 Ω).",
      D: "Chỉ hỗ trợ ghép nối điểm-điểm tối đa 2 trạm với khoảng cách giới hạn không quá 15 mét.",
    },
  },
  table: {
    mode: "single_choice",
    question:
      "Theo Bảng 4.12 so sánh tính năng sản phẩm Industrial Ethernet (Synergetic) và Ethernet văn phòng trong giáo trình, dải nhiệt độ làm việc và nguồn cấp tiêu chuẩn của Industrial Ethernet Hubs/Routers là bao nhiêu?",
    options: {
      A: "Nhiệt độ 5°C .. +40°C và nguồn cấp 110/220 VAC.",
      B: "Nhiệt độ -40°C .. +85°C và nguồn cấp 48 VDC.",
      C: "Nhiệt độ 0°C .. +60°C và nguồn cấp 24 VDC (Ethernet văn phòng là 5°C .. +40°C và 110/220 VAC).",
      D: "Nhiệt độ 0°C .. +45°C và nguồn cấp 12 VDC.",
    },
  },
  multi_tcpip: {
    mode: "multi_choice",
    question:
      "(Chọn nhiều đáp án) Trong kiến trúc TCP/IP, những giao thức nào sau đây thuộc lớp ứng dụng (Application Layer)?",
    options: {
      A: "FTP và TELNET",
      B: "SMTP",
      C: "SNMP và DNS",
      D: "ARP, RARP và ICMP",
    },
  },
  true_false_bus: {
    mode: "true_false",
    question:
      "(Đúng/sai) Đối tượng giao tiếp của mạng truyền thông công nghiệp chủ yếu là âm thanh (thoại) và hình ảnh (video) thời gian thực giữa các văn phòng điều hành.",
    options: {
      A: "Đúng",
      B: "Sai",
    },
  },
};

let currentSuggestions = [];
let currentGhostSuffix = "";
let activeSuggestIndex = 0;
let suggestTimer = null;
let latestBatchOutput = null;
let attachedFileName = null;
let selectedQuestionMode = "auto";
let lastSinglePredictState = null;

// Trạng thái chỉnh sửa sau OCR & chống dính dữ liệu OCR thô cũ
let isDirty = false;
let isRawTextDirty = false;
let attachedImageIsSupplementary = false;
let hasUserEditedSingle = false;
let isPredictingSingle = false;

// Trạng thái danh sách nhiều câu ngay trên Tab 1
let multiItems = [];
let multiSolveToken = 0;

// =============================================================================
// 0. HẠNG MỤC 5: GIAO DIỆN NỀN SÁNG MẶC ĐỊNH & TÙY CHỈNH CỠ CHỮ (localStorage)
// =============================================================================
const THEME_KEY = "a4i_novaflare_theme";
const FONT_KEY = "a4i_novaflare_font_px";
let currentFontPx = 15.5;

function applyTheme(theme) {
  const t = theme === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", t);
  const btn = document.getElementById("themeToggleBtn");
  if (btn) {
    btn.textContent = t === "dark" ? "🌙 Tối" : "☀️ Sáng";
  }
  try {
    localStorage.setItem(THEME_KEY, t);
  } catch (e) {}
}

function applyFontSize(px) {
  currentFontPx = Math.max(13.5, Math.min(20, Number(px) || 15.5));
  document.documentElement.style.setProperty("--base-font-size", `${currentFontPx}px`);
  try {
    localStorage.setItem(FONT_KEY, String(currentFontPx));
  } catch (e) {}
}

(function initAccessibilityPrefs() {
  let savedTheme = "light";
  let savedFont = 15.5;
  try {
    savedTheme = localStorage.getItem(THEME_KEY) || "light";
    savedFont = parseFloat(localStorage.getItem(FONT_KEY) || "15.5");
  } catch (e) {}
  applyTheme(savedTheme);
  applyFontSize(savedFont);
})();

document.getElementById("themeToggleBtn").addEventListener("click", () => {
  const cur = document.documentElement.getAttribute("data-theme") || "light";
  applyTheme(cur === "light" ? "dark" : "light");
});
document.getElementById("fontIncBtn").addEventListener("click", () => applyFontSize(currentFontPx + 1));
document.getElementById("fontDecBtn").addEventListener("click", () => applyFontSize(currentFontPx - 1));

// =============================================================================
// 0B. TIỆN ÍCH AN TOÀN HTML & FORMAT CÔNG THỨC TOÁN SẠCH (0 CDN)
// =============================================================================
function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// Bảng chuyển đổi LaTeX -> Unicode đầy đủ 7 nhóm (phòng thủ khi người dùng dán trực tiếp LaTeX vào Web UI, 0 CDN)
const LATEX_TO_UNICODE_UI = [
  [/\\(?:text|mathrm|mathbf|mathit|operatorname)\s*\{([^{}]+)\}/g, "$1"],
  [/(\d)\s*\\?\{\s*,\s*\\?\}\s*(\d)/g, "$1,$2"],
  [/\\mathbb\s*\{\s*N\s*\}/g, "ℕ"],
  [/\\mathbb\s*\{\s*Z\s*\}/g, "ℤ"],
  [/\\mathbb\s*\{\s*Q\s*\}/g, "ℚ"],
  [/\\mathbb\s*\{\s*R\s*\}/g, "ℝ"],
  [/\\mathbb\s*\{\s*C\s*\}/g, "ℂ"],
  [/\\mathbb\s*\{\s*P\s*\}/g, "ℙ"],
  [/\\mathbb\s*\{\s*H\s*\}/g, "ℍ"],
  [/\\mathbb\s*\{\s*E\s*\}/g, "𝔼"],
  [/\^\s*\{\s*\\circ\s*\}/g, "°"],
  [/\^\s*\\circ(?![A-Za-z])/g, "°"],
  [/\\degree(?![A-Za-z])/g, "°"],
  [/\\sqrt\s*\[3\]\s*\{([^{}]+)\}/g, "∛($1)"],
  [/\\sqrt\s*\[4\]\s*\{([^{}]+)\}/g, "∜($1)"],
  [/\\sqrt\s*\{([^{}]+)\}/g, "√($1)"],
  [/\\sqrt(?![A-Za-z])/g, "√"],
  [/\\Leftrightarrow(?![A-Za-z])/g, "⇔"],
  [/\\leftrightarrow(?![A-Za-z])/g, "↔"],
  [/\\Rightarrow(?![A-Za-z])/g, "⇒"],
  [/\\rightarrow(?![A-Za-z])/g, "→"],
  [/\\Leftarrow(?![A-Za-z])/g, "⇐"],
  [/\\leftarrow(?![A-Za-z])/g, "←"],
  [/\\subseteq(?![A-Za-z])/g, "⊆"],
  [/\\supseteq(?![A-Za-z])/g, "⊇"],
  [/\\setminus(?![A-Za-z])/g, "∖"],
  [/\\emptyset(?![A-Za-z])/g, "∅"],
  [/\\varnothing(?![A-Za-z])/g, "∅"],
  [/\\varepsilon(?![A-Za-z])/g, "ε"],
  [/\\parallel(?![A-Za-z])/g, "∥"],
  [/\\triangle(?![A-Za-z])/g, "△"],
  [/\\epsilon(?![A-Za-z])/g, "ε"],
  [/\\partial(?![A-Za-z])/g, "∂"],
  [/\\approx(?![A-Za-z])/g, "≈"],
  [/\\propto(?![A-Za-z])/g, "∝"],
  [/\\subset(?![A-Za-z])/g, "⊂"],
  [/\\supset(?![A-Za-z])/g, "⊃"],
  [/\\forall(?![A-Za-z])/g, "∀"],
  [/\\exists(?![A-Za-z])/g, "∃"],
  [/\\lambda(?![A-Za-z])/g, "λ"],
  [/\\varphi(?![A-Za-z])/g, "φ"],
  [/\\times(?![A-Za-z])/g, "×"],
  [/\\equiv(?![A-Za-z])/g, "≡"],
  [/\\simeq(?![A-Za-z])/g, "≃"],
  [/\\notin(?![A-Za-z])/g, "∉"],
  [/\\wedge(?![A-Za-z])/g, "∧"],
  [/\\infty(?![A-Za-z])/g, "∞"],
  [/\\angle(?![A-Za-z])/g, "∠"],
  [/\\nabla(?![A-Za-z])/g, "∇"],
  [/\\Gamma(?![A-Za-z])/g, "Γ"],
  [/\\Delta(?![A-Za-z])/g, "Δ"],
  [/\\Theta(?![A-Za-z])/g, "Θ"],
  [/\\Lambda(?![A-Za-z])/g, "Λ"],
  [/\\Sigma(?![A-Za-z])/g, "Σ"],
  [/\\Omega(?![A-Za-z])/g, "Ω"],
  [/\\omega(?![A-Za-z])/g, "ω"],
  [/\\theta(?![A-Za-z])/g, "θ"],
  [/\\alpha(?![A-Za-z])/g, "α"],
  [/\\gamma(?![A-Za-z])/g, "γ"],
  [/\\delta(?![A-Za-z])/g, "δ"],
  [/\\sigma(?![A-Za-z])/g, "σ"],
  [/\\cdot(?![A-Za-z])/g, "·"],
  [/\\prod(?![A-Za-z])/g, "∏"],
  [/\\lnot(?![A-Za-z])/g, "¬"],
  [/\\land(?![A-Za-z])/g, "∧"],
  [/\\perp(?![A-Za-z])/g, "⊥"],
  [/\\cong(?![A-Za-z])/g, "≅"],
  [/\\beta(?![A-Za-z])/g, "β"],
  [/\\zeta(?![A-Za-z])/g, "ζ"],
  [/\\div(?![A-Za-z])/g, "÷"],
  [/\\neq(?![A-Za-z])/g, "≠"],
  [/\\leq(?![A-Za-z])/g, "≤"],
  [/\\geq(?![A-Za-z])/g, "≥"],
  [/\\cup(?![A-Za-z])/g, "∪"],
  [/\\cap(?![A-Za-z])/g, "∩"],
  [/\\neg(?![A-Za-z])/g, "¬"],
  [/\\vee(?![A-Za-z])/g, "∨"],
  [/\\lor(?![A-Za-z])/g, "∨"],
  [/\\int(?![A-Za-z])/g, "∫"],
  [/\\sum(?![A-Za-z])/g, "∑"],
  [/\\sim(?![A-Za-z])/g, "~"],
  [/\\phi(?![A-Za-z])/g, "φ"],
  [/\\eta(?![A-Za-z])/g, "η"],
  [/\\tau(?![A-Za-z])/g, "τ"],
  [/\\rho(?![A-Za-z])/g, "ρ"],
  [/\\psi(?![A-Za-z])/g, "ψ"],
  [/\\Phi(?![A-Za-z])/g, "Φ"],
  [/\\Psi(?![A-Za-z])/g, "Ψ"],
  [/\\pm(?![A-Za-z])/g, "±"],
  [/\\mp(?![A-Za-z])/g, "∓"],
  [/\\ne(?![A-Za-z])/g, "≠"],
  [/\\le(?![A-Za-z])/g, "≤"],
  [/\\ge(?![A-Za-z])/g, "≥"],
  [/\\ll(?![A-Za-z])/g, "≪"],
  [/\\gg(?![A-Za-z])/g, "≫"],
  [/\\in(?![A-Za-z])/g, "∈"],
  [/\\to(?![A-Za-z])/g, "→"],
  [/\\pi(?![A-Za-z])/g, "π"],
  [/\\mu(?![A-Za-z])/g, "μ"],
  [/\\Pi(?![A-Za-z])/g, "Π"],
];

function _formatInlineMathTokens(escapedStr) {
  let s = escapedStr;
  // 1. Chuyển LaTeX thô (nếu người dùng tự dán) sang Unicode 7 nhóm
  if (s.includes("\\") || s.includes("^") || s.includes("{")) {
    for (const [pat, rep] of LATEX_TO_UNICODE_UI) {
      s = s.replace(pat, rep);
    }
  }
  // 2. Chuẩn hóa toán tử ASCII tương đương (đúng thứ tự ưu tiên `<=>` trước `<=` / `=>`!)
  s = s
    .replace(/&lt;=&gt;/g, "⇔")
    .replace(/&lt;-&gt;/g, "↔")
    .replace(/~=/g, "≈")
    .replace(/&lt;=/g, "≤")
    .replace(/&gt;=/g, "≥")
    .replace(/!=/g, "≠")
    .replace(/=&gt;/g, "⇒")
    .replace(/-&gt;/g, "→")
    .replace(/([0-9)])\s*\+-\s*(?=[A-Za-z0-9(])/g, "$1 ± ")
    .replace(/(^|[\s(\[=≈,;:])\+-\s+(?=[A-Za-z0-9(])/g, "$1± ")
    .replace(/\b([A-Za-z])\+-(?=[A-Za-z0-9(])/g, "$1 ± ")
    .replace(/(^|[\s(\[=≈,;:])\+-(?=\d|[A-Za-z(])/g, "$1±");
  // 3. Chỉ số trên tổng quát kiểu 10^-8, 10^{-8}, (1-p)^n, x^(a+b), 2^n, x^2
  s = s.replace(/(\d+|\)|[A-Za-zηεμΩλΔωφθαβγδεστπρ])\^\{([^{}]+)\}/g, "$1<sup>$2</sup>");
  s = s.replace(/(\d+|\)|[A-Za-zηεμΩλΔωφθαβγδεστπρ])\^\(([^()]{1,20})\)/g, "$1<sup>$2</sup>");
  s = s.replace(/(\d+|\)|[A-Za-zηεμΩλΔωφθαβγδεστπρ])\^(-?\d+|[A-Za-z])\b/g, "$1<sup>$2</sup>");
  // 4. Chỉ số dưới tổng quát cho MỌI tên biến toán/kỹ thuật (`P_err`, `f_cut`, `η_sys`, `T_3.5`, `X_{abc}`...)
  s = s.replace(/\b([A-Za-zηεμΩλΔωφθαβγδεστπρ])_\{([^{}]+)\}/g, "$1<sub>$2</sub>");
  s = s.replace(/\b([A-Za-zηεμΩλΔωφθαβγδεστπρ])_([A-Za-z0-9.]{1,8})\b/g, "$1<sub>$2</sub>");
  return s;
}

function _buildStackedFracHtml(numRaw, denRaw) {
  const numClean = _formatInlineMathTokens(String(numRaw || "").trim());
  const denClean = _formatInlineMathTokens(String(denRaw || "").trim());
  return `<span class="math-frac"><span class="math-num">${numClean}</span><span class="math-den">${denClean}</span></span>`;
}

function formatMathHtml(rawText) {
  let s = escapeHtml(String(rawText || ""));
  const fracHolders = [];
  const stashFrac = (num, den) => {
    const idx = fracHolders.length;
    fracHolders.push(_buildStackedFracHtml(num, den));
    return `@@MATHFRAC${idx}@@`;
  };

  // 1. LaTeX \frac{A}{B} hoặc \dfrac{A}{B} / \tfrac{A}{B}
  s = s.replace(/\\[dtc]?frac\{([^{}]+)\}\{([^{}]+)\}/g, (_, num, den) => stashFrac(num, den));

  // 2. Phân số tổng quát dạng `(tử số)/(mẫu số)` (không ảnh hưởng đơn vị như `kbit/s` hay `Đúng/Sai`)
  s = s.replace(
    /\(([^()]{2,48})\)\s*\/\s*\(([^()]{1,48})\)/g,
    (full, num, den) => (/[0-9=+\-×·^_]/.test(num + den) ? stashFrac(num, den) : full)
  );

  // 3. Phân số có mẫu trong ngoặc sau `=` / `≈`, VD: `T_MTBF = n / (v · R)` hoặc `f = 1 / (2 · π · R · C)`
  s = s.replace(
    /([=≈]\s*)\(?([A-Za-z0-9_ημΩ]+(?:\^\{?-?[A-Za-z0-9]+\}?)?)\)?\s*\/\s*\(([^()\n]{2,40})\)/g,
    (_, eq, num, den) => `${eq}${stashFrac(num, den)}`
  );

  // 4. Phân số có cả tử & mẫu trong ngoặc `(A) / (B)` (tránh đơn vị & chữ tiếng Việt dài)
  s = s.replace(
    /\(([^()\n]{1,36})\)\s*\/\s*\(([^()\n]{1,36})\)/g,
    (full, num, den) => {
      if (/[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]/i.test(num + den)) {
        return full;
      }
      return stashFrac(num, den);
    }
  );

  // 5. Phân số tỉ lệ biến có chỉ số dưới, VD: `T_S / T_B`, `R_eff / R` (không đụng `kbit/s`, `Đúng/Sai`, `A/B`)
  s = s.replace(
    /\b([A-Za-zη]_[A-Za-z0-9]+)\s*\/\s*([A-Za-zη](?:_[A-Za-z0-9]+)?)\b/g,
    (_, num, den) => stashFrac(num, den)
  );

  // 6. Format chỉ số trên/dưới & ký hiệu cho phần còn lại
  s = _formatInlineMathTokens(s);

  // 7. Khôi phục các khối phân số 2 tầng đã render
  s = s.replace(/@@MATHFRAC(\d+)@@/g, (_, idx) => fracHolders[Number(idx)] || "");
  return s;
}

function updateQuestionMathPreview() {
  const box = document.getElementById("questionMathPreview");
  const body = document.getElementById("questionMathPreviewBody");
  if (!box || !body) return;
  const txt = (document.getElementById("questionInput")?.value || "").trim();
  const hasMath =
    txt &&
    (/\\(?:d?frac|sqrt|mathbb|forall|exists|int|sum|infty|angle|perp|parallel|triangle|Omega|mu|lambda|Delta|alpha|beta|theta|phi|eta|tau)\b/.test(txt) ||
      /\d+\^\{?-?\d+\}?/.test(txt) ||
      /\)\^[nmk]\b/.test(txt) ||
      /\b[RTVIFPLZCEnpP]_(?:MTBF|MTTF|eff|max|min|avg|nom|ref|in|out|th|prop|slot|bit|frame|trans|OD|B|S|e|b|d|0|1|2|3)\b/.test(txt) ||
      /[=≈]\s*[^\s]+\s*\/\s*\([^)]+\)/.test(txt) ||
      /m\s*\(\s*1\s*[-–−]\s*p\s*\)\s*\^?\s*n\s*\/\s*n\b/.test(txt) ||
      /[×·÷±√≠≈≡≤≥∈∉⊂⊆∪∩∅ℕℤℚℝℂ∀∃⇒→⇔↔¬∧∨∞∂∫∑π∠°⊥∥△≅ΩμελΔωφθαβητ]/.test(txt) ||
      /(?:<=|>=|!=|<=>|=>|\+-|~=)/.test(txt));
  if (!hasMath) {
    box.classList.add("hidden");
    body.innerHTML = "";
    return;
  }
  body.innerHTML = formatMathHtml(txt);
  box.classList.remove("hidden");
}

function renderSafeMarkdown(rawText) {
  let s = formatMathHtml(String(rawText || "").trim());
  s = s.replace(/^---+$/gm, "<hr/>");
  s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
  s = s.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");
  return s;
}

function renderCitationsHTML(citations) {
  if (!citations || !citations.length) {
    return `<div class="empty-state">Không có trích dẫn ngữ cảnh.</div>`;
  }
  return citations
    .map((c, i) => {
      const badges = [];
      if (c.is_image_context) {
        badges.push(`<span class="mini-badge mini-badge-img">Ảnh đính kèm</span>`);
      }
      if (c.is_reference_matrix) {
        badges.push(`<span class="mini-badge mini-badge-matrix">Ma trận Bus</span>`);
      }
      if (c.neighbor_expanded) {
        badges.push(`<span class="mini-badge">Mở rộng ±1</span>`);
      }
      badges.push(`<span>Rerank: ${Number(c.rerank_score || 0).toFixed(4)}</span>`);
      return `
        <div class="citation-card">
          <div class="citation-head">
            <span>#${i + 1} • ${escapeHtml(c.source)}${c.page ? ` (Trang ${c.page})` : ""}</span>
            <div class="citation-badges">${badges.join("")}</div>
          </div>
          <div class="citation-body">${formatMathHtml(c.text)}</div>
        </div>
      `;
    })
    .join("");
}

function renderOptionScoreRows(options, selectedOptions, optionScores) {
  const letters = ["A", "B", "C", "D"].filter((k) => options && options[k]);
  const selectedSet = new Set(selectedOptions || []);
  return letters
    .map((k) => {
      const isSel = selectedSet.has(k);
      const sc = optionScores && optionScores[k] ? optionScores[k] : null;
      const pct = sc ? Math.round(Number(sc.prob || 0) * 100) : null;
      const marginTxt =
        sc && sc.margin !== undefined && sc.margin !== null
          ? `m=${Number(sc.margin) >= 0 ? "+" : ""}${Number(sc.margin).toFixed(1)}`
          : "";
      return `
        <div class="opt-result-row ${isSel ? "is-selected" : ""}">
          <div class="opt-result-main">
            <span class="opt-letter-badge">${k}</span>
            <span>${formatMathHtml(options[k])}</span>
          </div>
          ${
            pct !== null
              ? `<div class="opt-score-meter">
                   <div class="opt-mini-bar"><div class="opt-mini-fill" style="width:${pct}%"></div></div>
                   <span>${pct}%${marginTxt ? ` (${marginTxt})` : ""}</span>
                 </div>`
              : ""
          }
        </div>
      `;
    })
    .join("");
}

// =============================================================================
// 1. CHUYỂN ĐỔI 5 TAB GIAO DIỆN & NẠP HEALTH
// =============================================================================
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
    if (btn.dataset.tab === "tab-docker") {
      loadSystemAudit();
    }
  });
});

async function refreshHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    const pb = data.parameter_budget || {};
    document.getElementById("offlineBadge").textContent = data.offline_mode
      ? "100% OFFLINE"
      : "Local Mode";
    document.getElementById("paramBadge").textContent =
      `${pb.total_system_billion}B / ${pb.budget_limit_billion}B ${pb.within_7b_rule ? "✓" : "⚠️"}`;
    document.getElementById("backendBadge").textContent =
      `Backend: ${data.llm_backend || "auto"}`;

    const gpu = data.gpu || {};
    if (gpu.gpu_available) {
      const usedGb = (gpu.total_used_vram_mb / 1024).toFixed(2);
      const capGb = (gpu.total_capacity_vram_mb / 1024).toFixed(2);
      document.getElementById("gpuBadge").textContent =
        `${gpu.gpu_name}: ${usedGb} / ${capGb} GB`;
      const meterEl = document.getElementById("liveVramMeter");
      if (meterEl) {
        const pct = Math.min(100, Math.round((gpu.total_used_vram_mb / Math.max(gpu.total_capacity_vram_mb, 1)) * 100));
        meterEl.innerHTML = `
          <div class="dist-head">
            <span>VRAM Thực Tế: ${escapeHtml(gpu.gpu_name)}</span>
            <span>${Math.round(gpu.total_used_vram_mb)} / ${Math.round(gpu.total_capacity_vram_mb)} MB (${pct}%)</span>
          </div>
          <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
        `;
      }
    } else {
      document.getElementById("gpuBadge").textContent = "Thiết bị: Chế độ CPU";
    }
    document.getElementById("chunkBadge").textContent = `Chỉ mục: ${data.indexed_chunks} chunks`;
  } catch (err) {
    document.getElementById("paramBadge").textContent = "API đang khởi động...";
  }
}

// =============================================================================
// 2. BỘ CHỌN CHẾ ĐỘ CÂU HỎI & AUTOCOMPLETE (SINGLE QUESTION VIEW)
// =============================================================================
function setSingleQuestionMode(qmode) {
  selectedQuestionMode = qmode || "auto";
  document.querySelectorAll(".qmode-pill").forEach((p) => {
    p.classList.toggle("active", p.dataset.qmode === selectedQuestionMode);
  });
  const isTF = selectedQuestionMode === "true_false";
  optWraps.C.classList.toggle("hidden", isTF);
  optWraps.D.classList.toggle("hidden", isTF);
  if (isTF) {
    if (!optInputs.A.value.trim()) optInputs.A.value = "Đúng";
    if (!optInputs.B.value.trim()) optInputs.B.value = "Sai";
    optInputs.C.value = "";
    optInputs.D.value = "";
  }
}

document.querySelectorAll(".qmode-pill").forEach((pill) => {
  pill.addEventListener("click", () => {
    setSingleQuestionMode(pill.dataset.qmode);
    markSingleDirty();
  });
});

document.querySelectorAll("[data-demo]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const demo = DEMO_QUESTIONS[btn.dataset.demo];
    if (!demo) return;
    exitMultiWorkspace();
    resetUnifiedInput();
    questionInput.value = demo.question;
    ["A", "B", "C", "D"].forEach((k) => {
      optInputs[k].value = demo.options[k] || "";
    });
    setSingleQuestionMode(demo.mode || "single_choice");
    currentGhostSuffix = "";
    renderGhostText();
    suggestDropdown.classList.add("hidden");
    hasUserEditedSingle = true;
    if (lastSinglePredictState) markSingleDirty();
  });
});

function renderGhostText() {
  const typed = questionInput.value;
  if (typed && currentGhostSuffix) {
    ghostBackdrop.innerHTML =
      escapeHtml(typed) + `<span class="ghost-tail">${escapeHtml(currentGhostSuffix)}</span>`;
  } else {
    ghostBackdrop.innerHTML = "";
  }
}

function applySuggestion(item) {
  if (!item) return;
  questionInput.value = item.question;
  currentGhostSuffix = "";
  renderGhostText();
  suggestDropdown.classList.add("hidden");
  if (item.options) {
    ["A", "B", "C", "D"].forEach((k) => {
      optInputs[k].value = item.options[k] || "";
    });
    setSingleQuestionMode(!item.options.C && !item.options.D ? "true_false" : "auto");
  }
  questionInput.focus();
}

function renderDropdown() {
  if (!currentSuggestions.length) {
    suggestDropdown.classList.add("hidden");
    return;
  }
  suggestDropdown.innerHTML = currentSuggestions
    .map(
      (item, idx) => `
      <div class="suggest-item ${idx === activeSuggestIndex ? "active" : ""}" data-idx="${idx}">
        <div class="suggest-meta">
          <span>${escapeHtml(item.category)}${item.options ? " • Có sẵn phương án" : ""}</span>
          <span>${escapeHtml(item.source_hint || "")}</span>
        </div>
        <div class="suggest-q">${escapeHtml(item.question)}</div>
      </div>
    `
    )
    .join("");

  suggestDropdown.querySelectorAll(".suggest-item").forEach((el) => {
    el.addEventListener("mousedown", (e) => {
      e.preventDefault();
      applySuggestion(currentSuggestions[Number(el.dataset.idx)]);
    });
  });
  suggestDropdown.classList.remove("hidden");
}

async function fetchSuggestions(queryText) {
  try {
    const res = await fetch(`/api/suggest?q=${encodeURIComponent(queryText)}&limit=6`);
    const data = await res.json();
    currentSuggestions = data.suggestions || [];
    currentGhostSuffix = data.ghost_suffix || "";
    activeSuggestIndex = 0;

    if (currentSuggestions.length > 0) {
      tabHintTag.innerHTML = `Gợi ý (${data.latency_ms}ms) → nhấn <kbd>Tab</kbd> hoặc Click chọn`;
    } else {
      tabHintTag.innerHTML = `Gõ từ khóa → nhấn <kbd>Tab</kbd> hoặc Click gợi ý`;
    }
    renderGhostText();
    renderDropdown();
  } catch (e) {
    currentSuggestions = [];
    suggestDropdown.classList.add("hidden");
  }
}

questionInput.addEventListener("focus", () => fetchSuggestions(questionInput.value));
questionInput.addEventListener("blur", () => setTimeout(() => suggestDropdown.classList.add("hidden"), 150));
questionInput.addEventListener("input", () => {
  currentGhostSuffix = "";
  renderGhostText();
  clearTimeout(suggestTimer);
  suggestTimer = setTimeout(() => fetchSuggestions(questionInput.value), 55);
});
questionInput.addEventListener("keydown", (e) => {
  if (e.key === "Tab" && currentSuggestions.length > 0) {
    e.preventDefault();
    applySuggestion(currentSuggestions[activeSuggestIndex] || currentSuggestions[0]);
  } else if (e.key === "ArrowDown" && !suggestDropdown.classList.contains("hidden")) {
    e.preventDefault();
    activeSuggestIndex = (activeSuggestIndex + 1) % currentSuggestions.length;
    renderDropdown();
  } else if (e.key === "ArrowUp" && !suggestDropdown.classList.contains("hidden")) {
    e.preventDefault();
    activeSuggestIndex = (activeSuggestIndex - 1 + currentSuggestions.length) % currentSuggestions.length;
    renderDropdown();
  } else if (e.key === "Escape") {
    suggestDropdown.classList.add("hidden");
  }
});

// =============================================================================
// 3. KHỐI 1 (TRÊN CÙNG): UNIFIED DROPZONE + GLOBAL CTRL+V + /api/parse_input & /api/parse_text
// =============================================================================
const unifiedDropZone = document.getElementById("unifiedDropZone");
const unifiedFileInput = document.getElementById("unifiedFileInput");
const pasteClipboardBtn = document.getElementById("pasteClipboardBtn");
const chooseUnifiedBtn = document.getElementById("chooseUnifiedBtn");
const clearUnifiedBtn = document.getElementById("clearUnifiedBtn");
const autoSolveChk = document.getElementById("autoSolveChk");
const quickTextPasteBox = document.getElementById("quickTextPasteBox");
const quickTextSolveBtn = document.getElementById("quickTextSolveBtn");
const quickTextSplitOnlyBtn = document.getElementById("quickTextSplitOnlyBtn");
const quickTextClearBtn = document.getElementById("quickTextClearBtn");
const unifiedStatusPanel = document.getElementById("unifiedStatusPanel");
const unifiedSpinner = document.getElementById("unifiedSpinner");
const unifiedLoadingBar = document.getElementById("unifiedLoadingBar");
const qaImageThumb = document.getElementById("qaImageThumb");
const unifiedParseStatus = document.getElementById("unifiedParseStatus");
const unifiedWarningPill = document.getElementById("unifiedWarningPill");
const rawTextDirtyBadge = document.getElementById("rawTextDirtyBadge");
const ocrIncompleteBanner = document.getElementById("ocrIncompleteBanner");
const applyEditedTextBtn = document.getElementById("applyEditedTextBtn");
const applyAndSolveTextBtn = document.getElementById("applyAndSolveTextBtn");
const attachSupplementaryWrap = document.getElementById("attachSupplementaryWrap");
const attachSupplementaryImgChk = document.getElementById("attachSupplementaryImgChk");
const imageContextText = document.getElementById("imageContextText");
const rawContextDetails = document.getElementById("rawContextDetails");
const singleResultCard = document.getElementById("singleResultCard");
const dirtyResultNotice = document.getElementById("dirtyResultNotice");
const resultLoadingOverlay = document.getElementById("resultLoadingOverlay");
const resultLoadingTitle = document.getElementById("resultLoadingTitle");
const predictBtnEl = document.getElementById("predictBtn");

let activeParseController = null;
let parseSequenceId = 0;

function setRawTextDirty(flag) {
  isRawTextDirty = Boolean(flag);
  rawTextDirtyBadge.classList.toggle("hidden", !isRawTextDirty);
}

function markSingleDirty() {
  hasUserEditedSingle = true;
  // Phần 3.3: Hủy triệt để ngữ cảnh OCR cũ khi người dùng sửa tay câu hỏi/phương án
  attachedImageIsSupplementary = false;
  attachSupplementaryImgChk.checked = false;
  attachSupplementaryWrap.classList.add("hidden");
  if (lastSinglePredictState || !document.getElementById("resultContent").classList.contains("hidden")) {
    isDirty = true;
    dirtyResultNotice.classList.remove("hidden");
    predictBtnEl.textContent = "🔄 Cập nhật & Giải lại";
    predictBtnEl.classList.add("btn-dirty-update");
  } else {
    isDirty = true;
  }
}

function clearSingleDirty() {
  isDirty = false;
  dirtyResultNotice.classList.add("hidden");
  predictBtnEl.textContent = "⚡ Suy Luận Đáp Án";
  predictBtnEl.classList.remove("btn-dirty-update");
}

function setSingleLoadingState(loading, message = "Đang cập nhật & suy luận lại đáp án...") {
  isPredictingSingle = Boolean(loading);
  singleResultCard.classList.toggle("is-loading", loading);
  resultLoadingOverlay.classList.toggle("hidden", !loading);
  resultLoadingTitle.textContent = message;
  predictBtnEl.disabled = loading;
  applyEditedTextBtn.disabled = loading;
  applyAndSolveTextBtn.disabled = loading;
  if (quickTextSolveBtn) quickTextSolveBtn.disabled = loading;
  if (quickTextSplitOnlyBtn) quickTextSplitOnlyBtn.disabled = loading;
  if (loading) {
    predictBtnEl.textContent = "⏳ Đang suy luận...";
  } else if (isDirty) {
    predictBtnEl.textContent = "🔄 Cập nhật & Giải lại";
  } else {
    predictBtnEl.textContent = "⚡ Suy Luận Đáp Án";
  }
}

function resetUnifiedInput() {
  if (activeParseController) {
    activeParseController.abort();
    activeParseController = null;
  }
  attachedFileName = null;
  attachedImageIsSupplementary = false;
  setRawTextDirty(false);
  unifiedFileInput.value = "";
  imageContextText.value = "";
  if (quickTextPasteBox) quickTextPasteBox.value = "";
  qaImageThumb.removeAttribute("src");
  qaImageThumb.classList.add("hidden");
  unifiedStatusPanel.classList.add("hidden");
  unifiedSpinner.classList.add("hidden");
  unifiedLoadingBar.classList.add("hidden");
  clearUnifiedBtn.classList.add("hidden");
  unifiedWarningPill.classList.add("hidden");
  ocrIncompleteBanner.classList.add("hidden");
  attachSupplementaryWrap.classList.add("hidden");
  attachSupplementaryImgChk.checked = false;
}

function exitMultiWorkspace() {
  multiSolveToken++;
  multiItems = [];
  document.getElementById("multiQaWorkspace").classList.add("hidden");
  document.getElementById("singleQaWorkspace").classList.remove("hidden");
}

// Lắng nghe sửa văn bản trong khung trích xuất OCR -> hiện badge màu cam
imageContextText.addEventListener("input", () => {
  if (imageContextText.value.trim()) {
    setRawTextDirty(true);
  }
});

// Lắng nghe sửa trực tiếp trong ô Câu hỏi & 4 ô Phương án + phím tắt Ctrl+Enter
[questionInput, optInputs.A, optInputs.B, optInputs.C, optInputs.D].forEach((el) => {
  el.addEventListener("input", () => {
    markSingleDirty();
    if (el === questionInput) updateQuestionMathPreview();
  });
  el.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      runSinglePredict();
    }
  });
});

// Gọi POST /api/parse_text để tách lại từ văn bản đã sửa (không giữ rác OCR cũ!)
async function applyEditedTextFromBox(andSolve) {
  const rawTxt = imageContextText.value.trim();
  if (!rawTxt) {
    alert("Khung văn bản trích xuất đang rỗng. Hãy nhập hoặc dán nội dung câu hỏi + phương án!");
    return;
  }

  unifiedStatusPanel.classList.remove("hidden");
  unifiedSpinner.classList.remove("hidden");
  unifiedLoadingBar.classList.remove("hidden");
  applyEditedTextBtn.disabled = true;
  applyAndSolveTextBtn.disabled = true;
  unifiedParseStatus.textContent = "Đang tách lại câu hỏi & đáp án từ văn bản đã chỉnh sửa...";

  try {
    const res = await fetch("/api/parse_text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: rawTxt }),
    });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();

    unifiedSpinner.classList.add("hidden");
    unifiedLoadingBar.classList.add("hidden");
    setRawTextDirty(false);
    imageContextText.value = data.raw_text || rawTxt;

    const items = data.items || [];
    const totalQ = Number(data.total_questions || items.length || 0);

    // Chống dính OCR thô cũ: khi người dùng đã cập nhật từ văn bản sửa -> tắt ngữ cảnh ảnh thô cũ
    attachedImageIsSupplementary = false;
    attachSupplementaryImgChk.checked = false;
    attachSupplementaryWrap.classList.add("hidden");

    if (totalQ >= 2) {
      ocrIncompleteBanner.classList.add("hidden");
      unifiedWarningPill.classList.add("hidden");
      rawContextDetails.open = false;
      unifiedParseStatus.textContent = `✓ Đã cập nhật từ văn bản đã sửa → Tách được ${totalQ} câu hỏi`;
      enterMultiQuestionMode(items, "Văn bản đã chỉnh sửa", andSolve);
    } else if (totalQ === 1) {
      exitMultiWorkspace();
      ocrIncompleteBanner.classList.add("hidden");
      unifiedWarningPill.classList.add("hidden");
      const it = items[0];
      questionInput.value = it.question || "";
      ["A", "B", "C", "D"].forEach((k) => {
        optInputs[k].value = (it.options && it.options[k]) || "";
      });
      setSingleQuestionMode(it.detected_mode || "auto");
      currentGhostSuffix = "";
      renderGhostText();
      updateQuestionMathPreview();
      hasUserEditedSingle = true;

      if (it.warnings && it.warnings.length) {
        unifiedWarningPill.textContent = it.warnings.join(" | ");
        unifiedWarningPill.classList.remove("hidden");
      }

      if (andSolve) {
        unifiedParseStatus.textContent = it.auto_synthesized_tf
          ? "✓ Tự nhận diện Đúng/Sai ẩn (A: Đúng / B: Sai) • Đang giải ngay..."
          : "✓ Đã cập nhật câu hỏi sạch • Đang giải lại ngay...";
        await runSinglePredict();
        unifiedParseStatus.textContent = it.auto_synthesized_tf
          ? "✓ Đã nhận diện Đúng/Sai ẩn & trả lời xong!"
          : "✓ Đã cập nhật câu hỏi sạch & trả lời xong!";
      } else {
        unifiedParseStatus.textContent = it.auto_synthesized_tf
          ? "✓ Tự nhận diện Đúng/Sai ẩn → Đã điền sẵn A: Đúng / B: Sai."
          : "✓ Đã cập nhật sạch vào khung Câu hỏi & Phương án bên dưới.";
        markSingleDirty();
      }
    } else {
      exitMultiWorkspace();
      rawContextDetails.open = true;
      ocrIncompleteBanner.classList.remove("hidden");
      unifiedParseStatus.textContent = "Chưa tách đủ phương án A/B/C/D (hoặc A/B Đúng-Sai) từ văn bản vừa sửa.";
      if (!questionInput.value.trim()) {
        questionInput.value = data.raw_text || rawTxt;
        currentGhostSuffix = "";
        renderGhostText();
      }
      unifiedWarningPill.textContent =
        "Hãy bổ sung đủ nhãn A. / B. / C. / D. ở khung trên (hoặc điền thẳng vào ô A/B/C/D bên dưới)";
      unifiedWarningPill.classList.remove("hidden");
    }
  } catch (err) {
    unifiedSpinner.classList.add("hidden");
    unifiedLoadingBar.classList.add("hidden");
    unifiedParseStatus.textContent = "Lỗi tách lại văn bản: " + err.message;
  } finally {
    if (!isPredictingSingle) {
      applyEditedTextBtn.disabled = false;
      applyAndSolveTextBtn.disabled = false;
    }
  }
}

applyEditedTextBtn.addEventListener("click", () => applyEditedTextFromBox(false));
applyAndSolveTextBtn.addEventListener("click", () => applyEditedTextFromBox(true));

async function handleUnifiedFile(file) {
  if (!file) return;
  const fname = file.name || `pasted_${Date.now()}.png`;
  attachedFileName = fname;
  const isImage = (file.type && file.type.startsWith("image/")) || /\.(png|jpe?g|webp|bmp|tiff?)$/i.test(fname);

  // Hủy phiên OCR cũ nếu người dùng dán ảnh mới liên tiếp -> không bao giờ bị treo/đơ
  if (activeParseController) {
    activeParseController.abort();
  }
  const mySeq = ++parseSequenceId;
  const controller = new AbortController();
  activeParseController = controller;
  const timeoutId = setTimeout(() => controller.abort(), 45000);

  unifiedStatusPanel.classList.remove("hidden");
  unifiedSpinner.classList.remove("hidden");
  unifiedLoadingBar.classList.remove("hidden");
  clearUnifiedBtn.classList.remove("hidden");
  unifiedWarningPill.classList.add("hidden");
  ocrIncompleteBanner.classList.add("hidden");
  attachSupplementaryWrap.classList.add("hidden");
  attachSupplementaryImgChk.checked = false;
  attachedImageIsSupplementary = false;
  hasUserEditedSingle = false;
  setRawTextDirty(false);
  imageContextText.value = "";

  if (isImage) {
    qaImageThumb.classList.remove("hidden");
    const reader = new FileReader();
    reader.onload = (ev) => {
      if (mySeq === parseSequenceId) qaImageThumb.src = ev.target.result;
    };
    reader.readAsDataURL(file);
    unifiedParseStatus.textContent = `Bước 1/2: Đang nhận diện văn bản từ ảnh '${fname}' (Offline CPU)...`;
  } else {
    qaImageThumb.classList.add("hidden");
    qaImageThumb.removeAttribute("src");
    unifiedParseStatus.textContent = `Bước 1/2: Đang phân tách tệp đề thi '${fname}'...`;
  }

  try {
    const fd = new FormData();
    fd.append("file", file, fname);
    const res = await fetch("/api/parse_input", {
      method: "POST",
      body: fd,
      signal: controller.signal,
    });
    clearTimeout(timeoutId);
    if (mySeq !== parseSequenceId) return;

    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    if (mySeq !== parseSequenceId) return;

    unifiedSpinner.classList.add("hidden");
    unifiedLoadingBar.classList.add("hidden");
    imageContextText.value = data.raw_text || "";
    const items = data.items || [];
    const totalQ = Number(data.total_questions || items.length || 0);

    if (data.source_type === "image" && data.ocr_meta) {
      const invTag = data.ocr_meta.image_meta?.dark_mode_inverted ? " • Đảo nền tối" : "";
      unifiedParseStatus.textContent =
        `✓ ${data.ocr_meta.engine || "OCR"} (${data.ocr_meta.latency_ms}ms • ${data.ocr_meta.num_text_boxes} vùng chữ${invTag}) → Tách được ${totalQ} câu hỏi`;
    } else {
      unifiedParseStatus.textContent =
        `✓ Đã đọc tệp ${String(data.source_type || "").toUpperCase()} '${fname}' → Tách được ${totalQ} câu hỏi`;
    }

    if (totalQ >= 2) {
      rawContextDetails.open = false;
      ocrIncompleteBanner.classList.add("hidden");
      attachedImageIsSupplementary = false;
      enterMultiQuestionMode(items, fname, autoSolveChk.checked);
    } else if (totalQ === 1) {
      exitMultiWorkspace();
      ocrIncompleteBanner.classList.add("hidden");
      // Đã tách đủ câu hỏi & đáp án từ ảnh -> KHÔNG gửi lại raw OCR thô gây nhiễu/dính chữ lỗi
      attachedImageIsSupplementary = false;
      attachSupplementaryImgChk.checked = false;
      attachSupplementaryWrap.classList.add("hidden");

      const it = items[0];
      questionInput.value = it.question || "";
      ["A", "B", "C", "D"].forEach((k) => {
        optInputs[k].value = (it.options && it.options[k]) || "";
      });
      setSingleQuestionMode(it.detected_mode || "auto");
      currentGhostSuffix = "";
      renderGhostText();
      updateQuestionMathPreview();
      hasUserEditedSingle = false;

      if (it.warnings && it.warnings.length) {
        unifiedWarningPill.textContent = it.warnings.join(" | ");
        unifiedWarningPill.classList.remove("hidden");
      }
      if (autoSolveChk.checked) {
        unifiedParseStatus.textContent += it.auto_synthesized_tf
          ? " • Tự điền Đúng/Sai ẩn & đang giải ngay..."
          : " • Bước 2/2: Đang tự động suy luận...";
        await runSinglePredict();
        unifiedParseStatus.textContent = it.auto_synthesized_tf
          ? "✓ Đã nhận diện Đúng/Sai ẩn & trả lời xong!"
          : "✓ Đã phân tách & trả lời xong!";
      } else {
        if (it.auto_synthesized_tf) {
          unifiedParseStatus.textContent += " • Tự điền sẵn A: Đúng / B: Sai.";
        }
        clearSingleDirty();
      }
    } else {
      // KHÔNG dừng cụt khi ảnh thiếu đáp án -> tự mở rộng khung sửa, đổ toàn bộ chữ OCR thô + hiện banner hướng dẫn màu cam!
      exitMultiWorkspace();
      rawContextDetails.open = true;
      ocrIncompleteBanner.classList.remove("hidden");
      if ((data.raw_text || "").trim()) {
        // Nếu là sơ đồ/bảng phụ trợ, cho phép người dùng chọn đính kèm nếu muốn
        attachedImageIsSupplementary = isImage;
        if (isImage) {
          attachSupplementaryWrap.classList.remove("hidden");
          attachSupplementaryImgChk.checked = true;
        }
        // Tự điền câu hỏi nếu ô câu hỏi đang trống để người dùng tiện gõ tiếp A/B/C/D bên dưới
        if (!questionInput.value.trim()) {
          questionInput.value = data.raw_text.trim();
          currentGhostSuffix = "";
          renderGhostText();
        }
      } else {
        unifiedWarningPill.textContent = "Không phát hiện chữ rõ nét trong ảnh — thử chụp rõ/gần hơn";
        unifiedWarningPill.classList.remove("hidden");
      }
    }
  } catch (err) {
    clearTimeout(timeoutId);
    if (mySeq !== parseSequenceId) return;
    unifiedSpinner.classList.add("hidden");
    unifiedLoadingBar.classList.add("hidden");
    if (err.name === "AbortError") {
      unifiedParseStatus.textContent =
        "Quá thời gian chờ hoặc đã hủy do dán ảnh mới — kiểm tra server đang chạy rồi thử dán lại.";
    } else if (err instanceof TypeError) {
      unifiedParseStatus.textContent =
        "Không kết nối được tới máy chủ API (server có thể đã tắt hoặc đổi cổng). Hãy mở lại START_WEB_UI.bat!";
    } else {
      unifiedParseStatus.textContent = "Lỗi phân tích tệp: " + err.message;
    }
  } finally {
    if (activeParseController === controller) {
      activeParseController = null;
    }
    unifiedFileInput.value = "";
  }
}

chooseUnifiedBtn.addEventListener("click", () => unifiedFileInput.click());
clearUnifiedBtn.addEventListener("click", () => {
  resetUnifiedInput();
  if (multiItems.length) exitMultiWorkspace();
});
unifiedFileInput.addEventListener("change", () => {
  if (unifiedFileInput.files.length) handleUnifiedFile(unifiedFileInput.files[0]);
});

unifiedDropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  unifiedDropZone.classList.add("drag-over");
});
unifiedDropZone.addEventListener("dragleave", () => unifiedDropZone.classList.remove("drag-over"));
unifiedDropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  unifiedDropZone.classList.remove("drag-over");
  const file = e.dataTransfer?.files?.[0];
  if (file) handleUnifiedFile(file);
});

// Phần 1.1: Chuyển text/html sang văn bản giữ nguyên cấu trúc xuống dòng (khi text/plain bị gộp 1 dòng)
function htmlToStructuredPlainText(htmlStr) {
  if (!htmlStr) return "";
  let s = String(htmlStr)
    .replace(/<!--[\s\S]*?-->/g, "")
    .replace(/<(script|style|noscript)[^>]*>[\s\S]*?<\/\1>/gi, "")
    .replace(/<sup[^>]*>([\s\S]*?)<\/sup>/gi, "^{$1}")
    .replace(/<sub[^>]*>([\s\S]*?)<\/sub>/gi, "_{$1}")
    .replace(/<br\s*\/?>/gi, "\n")
    .replace(/<\/(?:p|li|div|tr|h[1-6]|section|article|blockquote|header|footer|dt|dd)>/gi, "\n")
    .replace(/<\/(?:td|th)>/gi, "\t");

  let decoded = s;
  try {
    const doc = new DOMParser().parseFromString(s, "text/html");
    decoded = doc.body ? doc.body.textContent || "" : s.replace(/<[^>]+>/g, "");
  } catch (e) {
    decoded = s.replace(/<[^>]+>/g, "");
  }

  return decoded
    .replace(/\u00a0/g, " ")
    .replace(/\r\n/g, "\n")
    .replace(/\r/g, "\n")
    .split("\n")
    .map((ln) => ln.replace(/[ \t]{2,}/g, " ").trim())
    .filter((ln, idx, arr) => ln.length > 0 || (idx > 0 && idx < arr.length - 1 && arr[idx - 1].length > 0))
    .join("\n")
    .trim();
}

function extractStructuredPasteText(clipboardData) {
  if (!clipboardData) return "";
  const plain = (clipboardData.getData("text/plain") || "")
    .replace(/\r\n/g, "\n")
    .replace(/\r/g, "\n")
    .trim();
  const htmlRaw = clipboardData.getData("text/html") || "";
  const plainLines = plain ? plain.split("\n").filter((l) => l.trim().length > 0) : [];

  // Nếu text/plain bị mất xuống dòng (gộp thành 1 đoạn dài) nhưng có text/html -> khôi phục \n từ thẻ khối HTML
  if (htmlRaw && (plainLines.length <= 1 || !plain)) {
    const fromHtml = htmlToStructuredPlainText(htmlRaw);
    const htmlLines = fromHtml ? fromHtml.split("\n").filter((l) => l.trim().length > 0) : [];
    if (htmlLines.length >= 2 && (!plain || fromHtml.length >= plain.length * 0.6)) {
      return fromHtml;
    }
  }
  return plain;
}

// Nhận diện nhanh đoạn text vừa dán có phải là trọn bộ Câu hỏi + Phương án (hoặc nhiều câu) hay không
function looksLikeFullExamText(raw) {
  const text = (raw || "").replace(/\r\n/g, "\n").trim();
  if (text.length < 18) return false;

  // 1) Nhiều câu hỏi liên tiếp (`Câu 1`, `Câu 2` / `Câu hỏi 1`, `Câu hỏi 2`)
  const qHeaders = text.match(/(?:^|\n)\s*(?:Câu(?:\s+hỏi)?|Cau(?:\s+hoi)?|Question|Bài|Bai)\s*\d+\s*[.:)\-]/gi);
  if (qHeaders && qHeaders.length >= 2) return true;

  // 2) Nhãn đầu dòng chuẩn: A./A)/A:/(A)/[A]/Đáp án A và B./B)/B:/(B)/[B]/Đáp án B
  const hasLineA =
    /(?:^|\n)\s*(?:[O0o○●◎◉◯□▢■▪•·]\s+)?(?:(?:Đáp\s*án|Phương\s*án|Lựa\s*chọn)\s+)?(?:\*{1,2})?(?:\(A\)|\[A\]|A\s*[.):\-])(?:\*{1,2})?\s*\S/im.test(
      text
    );
  const hasLineB =
    /(?:^|\n)\s*(?:[O0o○●◎◉◯□▢■▪•·]\s+)?(?:(?:Đáp\s*án|Phương\s*án|Lựa\s*chọn)\s+)?(?:\*{1,2})?(?:\(B\)|\[B\]|B\s*[.):\-])(?:\*{1,2})?\s*\S/im.test(
      text
    );
  if (hasLineA && hasLineB) return true;

  // 3) Copy thẻ HTML web thi: chữ cái `A` đứng riêng 1 dòng, nội dung ở dòng ngay dưới
  const hasSoloA = /(?:^|\n)\s*(?:\(A\)|\[A\]|A\s*[.):\-]?)\s*\n+\s*\S/im.test(text);
  const hasSoloB = /(?:^|\n)\s*(?:\(B\)|\[B\]|B\s*[.):\-]?)\s*\n+\s*\S/im.test(text);
  if (hasSoloA && hasSoloB) return true;

  // 4) Inline / dính nhãn 1 dòng (`?A. ... .B. ... .C. ... .D. ...`, `(A)...(B)...`, `**A.**...**B.**`, `A. Đúng B. Sai`)
  if (/(?:^|[\s?:)\].$*])(?:\*{1,2})?(?:\(A\)|\[A\]|A\s*[.):])(?:\*{1,2})?\s*\S[\s\S]*?(?:[\s.)\]$*])(?:\*{1,2})?(?:\(B\)|\[B\]|B\s*[.):])(?:\*{1,2})?\s*\S[\s\S]*?(?:[\s.)\]$*])(?:\*{1,2})?(?:\(C\)|\[C\]|C\s*[.):])(?:\*{1,2})?\s*\S[\s\S]*?(?:[\s.)\]$*])(?:\*{1,2})?(?:\(D\)|\[D\]|D\s*[.):])(?:\*{1,2})?\s*\S/i.test(text)) {
    return true;
  }
  if (/(?:^|[\s?:)\].$*])A\s*[.):]\s*(?:Đúng|Sai|True|False)[\s.]*B\s*[.):]\s*(?:Đúng|Sai|True|False)\b/i.test(text)) {
    return true;
  }

  // 5) Đánh số 1. 2. 3. 4. theo dòng hoặc inline
  if (
    /(?:^|\n)\s*1\s*[.):\-]\s+\S[\s\S]*\n\s*2\s*[.):\-]\s+\S[\s\S]*\n\s*3\s*[.):\-]\s+\S[\s\S]*\n\s*4\s*[.):\-]\s+\S/.test(
      text
    ) ||
    /(?:^|[\s?:)])1\s*[.):]\s+\S+[\s.]+2\s*[.):]\s+\S+[\s.]+3\s*[.):]\s+\S+[\s.]+4\s*[.):]\s+\S+/.test(text)
  ) {
    return true;
  }

  // 6) Nhãn chữ cái không dấu chấm (`A ...`, `B ...`, `C ...`, `D ...`)
  if (
    /(?:^|\n)\s*A\s+\S+/m.test(text) &&
    /(?:^|\n)\s*B\s+\S+/m.test(text) &&
    /(?:^|\n)\s*C\s+\S+/m.test(text) &&
    /(?:^|\n)\s*D\s+\S+/m.test(text)
  ) {
    return true;
  }

  // 7) Copy quiz web không nhãn: có dòng kết thúc `?` hoặc `:` + 2 dòng Đúng/Sai hoặc 4 dòng lựa chọn
  const lines = text
    .split("\n")
    .map((s) => s.trim())
    .filter(Boolean);
  if (lines.length >= 3) {
    const qIdx = lines.findIndex((ln) => ln.endsWith("?") || ln.endsWith(":"));
    if (qIdx >= 0) {
      const after = lines.slice(qIdx + 1);
      if (after.length === 4 && after.every((x) => x.length <= 220)) return true;
      if (after.length === 2 && after.every((x) => /^(?:đúng|sai|true|false)\b/i.test(x))) return true;
    }
  }

  // 8) Phần 1.3: Đúng/Sai ẩn (không ghi sẵn A. Đúng / B. Sai), kèm hàng rào chống câu hỏi mở/số liệu
  const forbiddenOpenTF =
    /\b(?:bao\s+nhiêu|bằng\s+mấy|là\s+gì|những\s+\S+(?:\s+\S+){0,4}\s+nào|các\s+\S+(?:\s+\S+){0,4}\s+nào|chọn\s+(?:2|3|4|hai|ba|bốn|nhiều)\s+(?:đáp\s+án|phương\s+án|ý|lựa\s+chọn))\b/i.test(
      text
    );
  const leftoverBCD = /(?:^|\n|\s{2,})\s*(?:\*\*|\*|\(|\[)?[B-Db-d]\s*[.):\]]\s+\S/m.test(text);
  if (!forbiddenOpenTF && !leftoverBCD) {
    if (
      /(?:\(\s*đúng\s*\/\s*sai\s*\)|\bđúng\s+hay\s+(?:là\s+)?sai\b|\bđúng\s*\/\s*sai\b|\bcó\s+đúng\s+(?:hay\s+)?không\b|\bđúng\s+không\b|\bchính\s+xác\s+hay\s+không\b|\btrue\s+or\s+false\b|\btrue\s*\/\s*false\b)/i.test(
        text
      )
    ) {
      return true;
    }
    const hasIntro =
      /\b(?:xét\s+(?:nhận\s+định|phát\s+biểu|khẳng\s+định|mệnh\s+đề|câu)|nhận\s+định\s+sau|phát\s+biểu\s+sau|khẳng\s+định\s+sau|mệnh\s+đề\s+sau|câu\s+sau\s+đây)\b/i.test(
        text
      );
    const hasPropMarker = /["“”'«»:]/.test(text);
    const hasClosing =
      /\b(?:lựa\s+chọn\s+nào\s+đúng|lựa\s+chọn\s+trên|nhận\s+định\s+trên|phát\s+biểu\s+trên|khẳng\s+định\s+trên|mệnh\s+đề\s+trên|là\s+đúng\s+hay\s+sai|có\s+chính\s+xác\s+không|có\s+đúng\s+không)\b/i.test(
        text
      );
    if (hasIntro && hasPropMarker && hasClosing) return true;
  }
  return false;
}

// Dán 1 phát cả Câu hỏi + Đáp án dạng Text -> tự gọi /api/parse_text phân vùng & giải ngay!
async function handlePastedExamText(rawText, andSolve) {
  const txt = (rawText || "").trim();
  if (!txt) return;

  if (activeParseController) {
    activeParseController.abort();
  }
  const mySeq = ++parseSequenceId;
  const controller = new AbortController();
  activeParseController = controller;
  const timeoutId = setTimeout(() => controller.abort(), 20000);

  attachedFileName = "pasted_text.txt";
  qaImageThumb.classList.add("hidden");
  qaImageThumb.removeAttribute("src");
  attachedImageIsSupplementary = false;
  attachSupplementaryImgChk.checked = false;
  attachSupplementaryWrap.classList.add("hidden");
  hasUserEditedSingle = false;
  setRawTextDirty(false);

  unifiedStatusPanel.classList.remove("hidden");
  unifiedSpinner.classList.remove("hidden");
  unifiedLoadingBar.classList.remove("hidden");
  clearUnifiedBtn.classList.remove("hidden");
  unifiedWarningPill.classList.add("hidden");
  ocrIncompleteBanner.classList.add("hidden");
  imageContextText.value = txt;
  if (quickTextPasteBox && quickTextPasteBox.value !== txt) {
    quickTextPasteBox.value = txt;
  }
  unifiedParseStatus.textContent = "Bước 1/2: Đang tự phân vùng Câu hỏi & Phương án từ văn bản vừa dán...";

  try {
    const res = await fetch("/api/parse_text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: txt }),
      signal: controller.signal,
    });
    clearTimeout(timeoutId);
    if (mySeq !== parseSequenceId) return;
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    if (mySeq !== parseSequenceId) return;

    unifiedSpinner.classList.add("hidden");
    unifiedLoadingBar.classList.add("hidden");
    imageContextText.value = data.raw_text || txt;

    const items = data.items || [];
    const totalQ = Number(data.total_questions || items.length || 0);

    if (totalQ >= 2) {
      rawContextDetails.open = false;
      ocrIncompleteBanner.classList.add("hidden");
      unifiedWarningPill.classList.add("hidden");
      unifiedParseStatus.textContent = `✓ Đã tự phân vùng văn bản vừa dán → Tách được ${totalQ} câu hỏi`;
      enterMultiQuestionMode(items, "Văn bản vừa dán (Ctrl+V)", andSolve);
    } else if (totalQ === 1) {
      exitMultiWorkspace();
      rawContextDetails.open = false;
      ocrIncompleteBanner.classList.add("hidden");
      unifiedWarningPill.classList.add("hidden");
      const it = items[0];
      questionInput.value = it.question || "";
      ["A", "B", "C", "D"].forEach((k) => {
        optInputs[k].value = (it.options && it.options[k]) || "";
      });
      setSingleQuestionMode(it.detected_mode || "auto");
      currentGhostSuffix = "";
      renderGhostText();
      updateQuestionMathPreview();
      suggestDropdown.classList.add("hidden");

      if (it.warnings && it.warnings.length) {
        unifiedWarningPill.textContent = it.warnings.join(" | ");
        unifiedWarningPill.classList.remove("hidden");
      }
      if (andSolve) {
        unifiedParseStatus.textContent = it.auto_synthesized_tf
          ? "✓ Tự nhận diện Đúng/Sai ẩn (A: Đúng / B: Sai) • Bước 2/2: Đang trả lời ngay..."
          : "✓ Đã tự phân vùng Câu hỏi & Đáp án • Bước 2/2: Đang trả lời ngay...";
        await runSinglePredict();
        unifiedParseStatus.textContent = it.auto_synthesized_tf
          ? "✓ Đã tự nhận diện Đúng/Sai ẩn & trả lời xong! (Dán câu mới vào ô trên để tiếp tục)"
          : "✓ Đã tự phân vùng & trả lời xong! (Dán câu mới vào ô trên để tiếp tục)";
      } else {
        unifiedParseStatus.textContent = it.auto_synthesized_tf
          ? "✓ Tự nhận diện Đúng/Sai ẩn → Đã điền sẵn A: Đúng / B: Sai."
          : "✓ Đã tự phân vùng sạch vào khung Câu hỏi & Phương án bên dưới.";
        clearSingleDirty();
      }
    } else {
      exitMultiWorkspace();
      rawContextDetails.open = true;
      ocrIncompleteBanner.classList.remove("hidden");
      unifiedParseStatus.textContent = "Chưa nhận diện đủ nhãn phương án A/B/C/D trong văn bản vừa dán.";
      questionInput.value = data.raw_text || txt;
      currentGhostSuffix = "";
      renderGhostText();
      updateQuestionMathPreview();
      unifiedWarningPill.textContent =
        "Hãy kiểm tra lại nhãn A. / B. / C. / D. ở khung trên rồi bấm [⚡ Cập nhật & Giải lại ngay]";
      unifiedWarningPill.classList.remove("hidden");
    }
  } catch (err) {
    clearTimeout(timeoutId);
    if (mySeq !== parseSequenceId) return;
    unifiedSpinner.classList.add("hidden");
    unifiedLoadingBar.classList.add("hidden");
    if (err.name === "AbortError") {
      unifiedParseStatus.textContent = "Đã hủy phiên tách cũ do có dữ liệu mới vừa dán.";
    } else {
      unifiedParseStatus.textContent = "Lỗi phân vùng văn bản: " + err.message;
    }
  } finally {
    if (activeParseController === controller) {
      activeParseController = null;
    }
  }
}

// Dán Ctrl+V TOÀN CỤC (capture phase) trên Tab 1 — hỗ trợ cả ẢNH lẫn TEXT trọn bộ Câu hỏi + A/B/C/D!
window.addEventListener(
  "paste",
  (e) => {
    const tabQa = document.getElementById("tab-qa");
    if (!tabQa || !tabQa.classList.contains("active")) return;

    const cd = e.clipboardData;
    if (!cd) return;

    // Nhánh 1: Ảnh trong clipboardData.items (Win+Shift+S / Snipping Tool / Copy Image)
    const items = cd.items || [];
    for (const item of items) {
      if (item.kind === "file" && item.type && item.type.startsWith("image/")) {
        e.preventDefault();
        const f = item.getAsFile();
        if (f) handleUnifiedFile(f);
        return;
      }
    }

    // Nhánh 2: File ảnh copy từ Windows Explorer (clipboardData.files)
    const files = cd.files || [];
    for (const f of files) {
      if ((f.type && f.type.startsWith("image/")) || /\.(png|jpe?g|webp|bmp)$/i.test(f.name || "")) {
        e.preventDefault();
        handleUnifiedFile(f);
        return;
      }
    }

    // Nhánh 3: Copy 1 phát cả Câu hỏi + Đáp án dạng TEXT -> bảo toàn \n từ text/html & tự phân vùng!
    const pastedText = extractStructuredPasteText(cd);
    if (!pastedText) return;

    const target = e.target;
    const isEditable =
      target &&
      (target.tagName === "TEXTAREA" ||
        target.tagName === "INPUT" ||
        target.isContentEditable);

    // Nếu đang dán vào Ô Dán Nhanh trên cùng -> thay thế câu cũ & tự phân vùng + giải ngay!
    if (quickTextPasteBox && target === quickTextPasteBox) {
      if (looksLikeFullExamText(pastedText) || !quickTextPasteBox.value.trim()) {
        e.preventDefault();
        quickTextPasteBox.value = pastedText;
        handlePastedExamText(pastedText, autoSolveChk.checked);
      } else {
        setTimeout(() => {
          const v = quickTextPasteBox.value.trim();
          if (looksLikeFullExamText(v)) {
            handlePastedExamText(v, autoSolveChk.checked);
          }
        }, 40);
      }
      return;
    }

    // Nếu đang sửa trong ô từng phương án A/B/C/D, khung sửa OCR thô, hoặc ô sửa nhanh thẻ nhiều câu -> cho dán bình thường
    if (isEditable && target !== questionInput) {
      return;
    }

    // Nếu đang dán vào ô Câu hỏi: chỉ tự tách khi văn bản có chứa trọn bộ Câu hỏi + Phương án
    if (target === questionInput) {
      if (looksLikeFullExamText(pastedText)) {
        e.preventDefault();
        handlePastedExamText(pastedText, autoSolveChk.checked);
      }
      return;
    }

    // Nếu bấm Ctrl+V ở bất kỳ vùng trống nào trên Tab 1 -> tự phân vùng & giải luôn!
    if (pastedText.length >= 12) {
      e.preventDefault();
      handlePastedExamText(pastedText, autoSolveChk.checked);
    }
  },
  { capture: true }
);

// Nút "Dán Text / Ảnh (Ctrl+V)" đọc cả Ảnh lẫn Văn bản từ Clipboard
pasteClipboardBtn.addEventListener("click", async () => {
  if (!navigator.clipboard) {
    alert("Trình duyệt không hỗ trợ nút đọc Clipboard trực tiếp — hãy bấm phím Ctrl+V trực tiếp trên trang!");
    return;
  }
  try {
    if (navigator.clipboard.read) {
      const clipItems = await navigator.clipboard.read();
      // Ưu tiên 1: Hình ảnh
      for (const ci of clipItems) {
        const imgType = ci.types.find((t) => t.startsWith("image/"));
        if (imgType) {
          const blob = await ci.getType(imgType);
          const ext = imgType.split("/")[1] || "png";
          const file = new File([blob], `clipboard_${Date.now()}.${ext}`, { type: imgType });
          await handleUnifiedFile(file);
          return;
        }
      }
      // Ưu tiên 2: Văn bản câu hỏi + đáp án (khôi phục \n từ text/html nếu text/plain bị gộp 1 dòng)
      for (const ci of clipItems) {
        if (ci.types.includes("text/plain") || ci.types.includes("text/html")) {
          let plainTxt = "";
          let htmlTxt = "";
          if (ci.types.includes("text/plain")) {
            plainTxt = (await (await ci.getType("text/plain")).text()).replace(/\r\n/g, "\n").trim();
          }
          if (ci.types.includes("text/html")) {
            htmlTxt = await (await ci.getType("text/html")).text();
          }
          const plainLines = plainTxt ? plainTxt.split("\n").filter((l) => l.trim().length > 0) : [];
          let txt = plainTxt;
          if (htmlTxt && (plainLines.length <= 1 || !plainTxt)) {
            const fromHtml = htmlToStructuredPlainText(htmlTxt);
            const htmlLines = fromHtml ? fromHtml.split("\n").filter((l) => l.trim().length > 0) : [];
            if (htmlLines.length >= 2 && (!plainTxt || fromHtml.length >= plainTxt.length * 0.6)) {
              txt = fromHtml;
            }
          }
          if (txt) {
            await handlePastedExamText(txt, autoSolveChk.checked);
            return;
          }
        }
      }
    }
    if (navigator.clipboard.readText) {
      const txt = (await navigator.clipboard.readText()).trim();
      if (txt) {
        await handlePastedExamText(txt, autoSolveChk.checked);
        return;
      }
    }
    alert("Clipboard đang trống. Hãy copy câu hỏi + đáp án (Ctrl+C) hoặc chụp ảnh (Win+Shift+S) rồi thử lại!");
  } catch (err) {
    alert("Không đọc được Clipboard tự động (" + err.message + "). Bạn hãy bấm thẳng phím Ctrl+V vào Ô Dán Nhanh phía trên!");
  }
});

// Nút & phím tắt cho Ô Dán Nhanh Câu hỏi + Đáp án (Text) ở trên cùng Tab 1
if (quickTextSolveBtn && quickTextPasteBox) {
  quickTextSolveBtn.addEventListener("click", () => {
    const v = quickTextPasteBox.value.trim();
    if (!v) {
      quickTextPasteBox.focus();
      alert("Hãy dán (Ctrl+V) câu hỏi + các phương án A/B/C/D vào Ô Dán Nhanh trước!");
      return;
    }
    handlePastedExamText(v, true);
  });
}
if (quickTextSplitOnlyBtn && quickTextPasteBox) {
  quickTextSplitOnlyBtn.addEventListener("click", () => {
    const v = quickTextPasteBox.value.trim();
    if (!v) {
      quickTextPasteBox.focus();
      alert("Hãy dán (Ctrl+V) câu hỏi + các phương án A/B/C/D vào Ô Dán Nhanh trước!");
      return;
    }
    handlePastedExamText(v, false);
  });
}
if (quickTextClearBtn && quickTextPasteBox) {
  quickTextClearBtn.addEventListener("click", () => {
    quickTextPasteBox.value = "";
    quickTextPasteBox.focus();
  });
}
if (quickTextPasteBox) {
  quickTextPasteBox.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      const v = quickTextPasteBox.value.trim();
      if (v) handlePastedExamText(v, true);
    }
  });
}

// =============================================================================
// 4. TRƯỜNG HỢP A: SUY LUẬN 1 CÂU HỎI & PHẢN HỒI (TAB 1)
// =============================================================================
document.getElementById("clearBtn").addEventListener("click", () => {
  questionInput.value = "";
  ["A", "B", "C", "D"].forEach((k) => (optInputs[k].value = ""));
  setSingleQuestionMode("auto");
  currentGhostSuffix = "";
  renderGhostText();
  updateQuestionMathPreview();
  resetUnifiedInput();
  lastSinglePredictState = null;
  hasUserEditedSingle = false;
  clearSingleDirty();
  document.getElementById("resultContent").classList.add("hidden");
  document.getElementById("emptyResultState").classList.remove("hidden");
});

async function runSinglePredict() {
  if (isPredictingSingle) return;

  const question = questionInput.value.trim();
  const isTF = selectedQuestionMode === "true_false" || (!optInputs.C.value.trim() && !optInputs.D.value.trim());
  const options = isTF
    ? { A: optInputs.A.value.trim(), B: optInputs.B.value.trim() }
    : {
        A: optInputs.A.value.trim(),
        B: optInputs.B.value.trim(),
        C: optInputs.C.value.trim(),
        D: optInputs.D.value.trim(),
      };

  if (!question || !options.A || !options.B || (!isTF && (!options.C || !options.D))) {
    alert("Vui lòng nhập đủ câu hỏi và các phương án (2 phương án cho Đúng/Sai hoặc 4 phương án A/B/C/D)!");
    return;
  }

  document.getElementById("feedbackStatusText").textContent = "";
  setSingleLoadingState(
    true,
    isDirty ? "Đang cập nhật & suy luận lại theo nội dung mới sửa..." : "Đang truy xuất tài liệu & suy luận đáp án..."
  );

  try {
    const mode = document.getElementById("modeSelect").value;
    const imgCtxVal = imageContextText.value.trim();
    const payload = {
      question,
      options,
      mode,
      question_mode: selectedQuestionMode,
    };
    // CHỐNG DÍNH DỮ LIỆU OCR THÔ CŨ (Phần 3.3):
    // Chỉ gửi image_context khi ảnh là sơ đồ/bảng phụ trợ độc lập (total_questions == 0),
    // người dùng CHƯA sửa tay nội dung câu hỏi/phương án VÀ đang bật checkbox đính kèm ngữ cảnh phụ trợ.
    if (
      !hasUserEditedSingle &&
      !isDirty &&
      attachedImageIsSupplementary &&
      attachSupplementaryImgChk.checked &&
      imgCtxVal &&
      attachedFileName &&
      /\.(png|jpe?g|webp|bmp)$/i.test(attachedFileName) &&
      imgCtxVal !== question
    ) {
      payload.image_context = imgCtxVal;
      payload.image_filename = attachedFileName;
    }

    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();

    lastSinglePredictState = {
      question,
      options,
      data,
    };

    document.getElementById("emptyResultState").classList.add("hidden");
    document.getElementById("resultContent").classList.remove("hidden");

    const qTypeLabel = ROUTER_LABELS[data.question_type] || data.question_type || "Tra cứu";
    const qModeLabel = QMODE_LABELS[data.question_mode] || data.question_mode || "1 đáp án";
    const marginStr =
      data.confidence_margin !== null && data.confidence_margin !== undefined
        ? Number(data.confidence_margin).toFixed(2)
        : "N/A";

    document.getElementById("qaTelemetryRow").innerHTML = `
      <span class="tag-pill tag-ok">Dạng: ${escapeHtml(qModeLabel)}</span>
      <span class="tag-pill tag-router">Router: ${escapeHtml(qTypeLabel)}</span>
      <span class="tag-pill">Margin: ${marginStr}</span>
      <span class="tag-pill">${escapeHtml(data.llm_backend)} • ${escapeHtml(data.mode)}</span>
      ${data.verification_source ? `<span class="tag-pill tag-ok">${escapeHtml(data.verification_source)}</span>` : ""}
      ${data.used_image_context ? `<span class="tag-pill tag-warn">Kèm ngữ cảnh sơ đồ Ảnh</span>` : ""}
      ${data.verifier_triggered && !data.verification_source ? `<span class="tag-pill tag-warn">Kiểm chứng sâu / Cross-Check</span>` : ""}
      ${data.low_confidence_warning ? `<span class="tag-pill tag-warn">Cảnh báo độ tin cậy sát ngưỡng</span>` : ""}
      ${data.keyword_trace_saved ? `<span class="tag-pill tag-ok">Đã lưu vết từ khóa</span>` : ""}
    `;

    const predAns = data.predicted_answer || data.answer;
    const selOpts = data.selected_options || [predAns];
    document.getElementById("answerLetter").textContent = predAns;
    document.getElementById("answerModeTitle").textContent =
      selOpts.length > 1
        ? `Đáp án hệ thống chọn (${selOpts.length} phương án đúng)`
        : "Đáp án hệ thống lựa chọn";

    const selectedTextsHtml = selOpts
      .map((k) => `<div><strong>${k}.</strong> ${formatMathHtml(options[k] || "")}</div>`)
      .join("");
    document.getElementById("answerFullText").innerHTML = selectedTextsHtml;
    document.getElementById("reasoningText").innerHTML = formatMathHtml(data.reasoning);
    document.getElementById("singleOptionScoresList").innerHTML = renderOptionScoreRows(
      options,
      selOpts,
      data.option_scores || {}
    );
    document.getElementById("latencyBadge").textContent =
      `Tổng: ${(data.latency_ms / 1000).toFixed(2)}s (Ret: ${Math.round(data.retrieval_ms)}ms | LLM: ${Math.round(data.llm_ms)}ms)`;
    document.getElementById("citationsList").innerHTML = renderCitationsHTML(data.citations);

    clearSingleDirty();
    refreshHealth();
    singleResultCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (err) {
    alert("Lỗi khi suy luận: " + err.message);
  } finally {
    setSingleLoadingState(false);
  }
}

document.getElementById("predictBtn").addEventListener("click", runSinglePredict);

async function sendFeedbackRequest(action, payloadObj, statusEl) {
  try {
    const res = await fetch("/api/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action, ...payloadObj }),
    });
    if (!res.ok) throw new Error(await res.text());
    const out = await res.json();
    if (out.read_only) {
      statusEl.textContent = "Đang ở chế độ read-only (Docker thi đấu) — không ghi ra đĩa.";
    } else if (action === "confirm_keywords") {
      const kws = (out.trace_result?.keywords || []).slice(0, 4).join(", ");
      statusEl.textContent = `✓ Đã lưu vết từ khóa (${kws || "ok"}) — không cache đáp án.`;
    } else {
      statusEl.textContent = "⚑ Đã ghi nhận báo sai vào feedback_review.jsonl để rà soát.";
    }
  } catch (err) {
    statusEl.textContent = "Lỗi gửi phản hồi: " + err.message;
  }
}

document.getElementById("saveKeywordTraceBtn").addEventListener("click", () => {
  if (!lastSinglePredictState) return;
  const { question, options, data } = lastSinglePredictState;
  const chunkIds = (data.citations || []).map((c) => c.chunk_id).filter((id) => Number(id) >= 0);
  sendFeedbackRequest(
    "confirm_keywords",
    {
      question,
      options,
      predicted_answer: data.predicted_answer || data.answer,
      selected_options: data.selected_options || [data.answer],
      question_mode: data.question_mode,
      retrieved_chunk_ids: chunkIds,
    },
    document.getElementById("feedbackStatusText")
  );
});

document.getElementById("flagWrongBtn").addEventListener("click", () => {
  if (!lastSinglePredictState) return;
  const { question, options, data } = lastSinglePredictState;
  const chunkIds = (data.citations || []).map((c) => c.chunk_id).filter((id) => Number(id) >= 0);
  sendFeedbackRequest(
    "flag_wrong",
    {
      question,
      options,
      predicted_answer: data.predicted_answer || data.answer,
      selected_options: data.selected_options || [data.answer],
      question_mode: data.question_mode,
      retrieved_chunk_ids: chunkIds,
      note: "Người dùng đánh dấu sai từ Tab 1",
    },
    document.getElementById("feedbackStatusText")
  );
});

// =============================================================================
// 5. TRƯỜNG HỢP B: HIỆN HẾT 1 THỂ NHIỀU CÂU HỎI NGAY TRÊN TAB 1
// =============================================================================
function enterMultiQuestionMode(items, sourceFilename, autoSolve) {
  multiSolveToken++;
  multiItems = items.map((it, idx) => ({
    index: idx,
    id: it.id || `Câu ${idx + 1}`,
    question: it.question || "",
    options: Object.assign({}, it.options || {}),
    question_mode: it.detected_mode || "single_choice",
    warnings: it.warnings || [],
    editing: false,
    status: "pending", // pending | solving | done | error
    result: null,
    error: null,
  }));

  document.getElementById("singleQaWorkspace").classList.add("hidden");
  document.getElementById("multiQaWorkspace").classList.remove("hidden");
  document.getElementById("multiHeaderTitle").textContent =
    `Bộ Đề: ${sourceFilename} (${multiItems.length} câu hỏi — Hiển thị trọn bộ trên Tab 1)`;

  renderMultiSummaryAndCards();
  if (autoSolve) {
    solveAllMultiQuestions();
  }
}

function renderMultiSummaryAndCards() {
  const total = multiItems.length;
  const doneCount = multiItems.filter((it) => it.status === "done").length;
  const solvingItem = multiItems.find((it) => it.status === "solving");
  const pct = total ? Math.round((doneCount / total) * 100) : 0;

  document.getElementById("multiProgressFill").style.width = `${pct}%`;
  const progLabel = document.getElementById("multiProgressLabel");
  if (solvingItem) {
    progLabel.textContent = `Đang giải ${doneCount + 1} / ${total} câu (${solvingItem.id})...`;
  } else if (doneCount === total && total > 0) {
    progLabel.textContent = `✓ Đã hoàn tất giải toàn bộ ${total} / ${total} câu hỏi!`;
  } else {
    progLabel.textContent = `Đã tách sẵn ${total} câu hỏi (${doneCount}/${total} đã giải).`;
  }

  // Bảng Đáp Án Tổng Hợp Nhanh
  const stripEl = document.getElementById("multiSummaryStrip");
  stripEl.innerHTML = multiItems
    .map((it) => {
      const ans = it.result ? it.result.predicted_answer || it.result.answer : it.status === "solving" ? "..." : "—";
      const cls = it.status === "done" ? "done" : it.status === "solving" ? "solving" : "";
      return `<button type="button" class="summary-ans-pill ${cls}" data-scroll-card="${it.index}">${escapeHtml(it.id)}: <span>${escapeHtml(ans)}</span></button>`;
    })
    .join("");

  stripEl.querySelectorAll("[data-scroll-card]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const card = document.getElementById(`multiCard_${btn.dataset.scrollCard}`);
      if (card) card.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  });

  // Danh sách thẻ câu hỏi chi tiết
  const listEl = document.getElementById("multiCardsList");
  listEl.innerHTML = multiItems.map((it) => renderSingleMultiCardHTML(it)).join("");
  bindMultiCardEvents();
}

function renderSingleMultiCardHTML(it) {
  const res = it.result;
  const selOpts = res ? res.selected_options || [res.answer] : [];
  const optScores = res ? res.option_scores || {} : {};
  const ansText = res ? res.predicted_answer || res.answer : null;
  const modeLabel = QMODE_LABELS[it.question_mode] || it.question_mode;
  const isSolving = it.status === "solving";
  const isTF = it.question_mode === "true_false";

  let statusPill = `<span class="tag-pill">Chờ giải</span>`;
  if (isSolving) {
    statusPill = `<span class="tag-pill tag-warn">⏳ Đang suy luận...</span>`;
  } else if (it.status === "done" && res) {
    statusPill = `<span class="tag-pill tag-ok">✓ Chốt: ${escapeHtml(ansText)} (${(res.latency_ms / 1000).toFixed(2)}s)</span>`;
  } else if (it.status === "error") {
    statusPill = `<span class="tag-pill tag-warn">Lỗi: ${escapeHtml(it.error || "")}</span>`;
  }

  const inlineEditorHtml = it.editing
    ? `
      <div class="multi-inline-editor">
        <div>
          <label>Nội dung câu hỏi (${escapeHtml(it.id)})</label>
          <textarea class="multi-edit-q" rows="3">${escapeHtml(it.question)}</textarea>
        </div>
        <div class="multi-inline-opts-grid">
          <div><label>Phương án A</label><textarea class="multi-edit-opt" data-letter="A" rows="2">${escapeHtml(it.options.A || "")}</textarea></div>
          <div><label>Phương án B</label><textarea class="multi-edit-opt" data-letter="B" rows="2">${escapeHtml(it.options.B || "")}</textarea></div>
          ${
            isTF
              ? ""
              : `<div><label>Phương án C</label><textarea class="multi-edit-opt" data-letter="C" rows="2">${escapeHtml(it.options.C || "")}</textarea></div>
                 <div><label>Phương án D</label><textarea class="multi-edit-opt" data-letter="D" rows="2">${escapeHtml(it.options.D || "")}</textarea></div>`
          }
        </div>
        <div class="btn-group">
          <button type="button" class="btn btn-primary btn-sm multi-save-resolve-btn" data-idx="${it.index}">🔄 Cập nhật &amp; Giải lại câu này</button>
          <button type="button" class="btn btn-secondary btn-sm multi-cancel-edit-btn" data-idx="${it.index}">Hủy sửa</button>
        </div>
      </div>
    `
    : "";

  return `
    <article class="multi-q-card ${isSolving ? "is-loading" : ""}" id="multiCard_${it.index}">
      <div class="multi-q-head">
        <div class="multi-q-title-group">
          <span class="multi-q-id">${escapeHtml(it.id)}</span>
          <span class="tag-pill tag-router">${escapeHtml(modeLabel)}</span>
          ${statusPill}
          ${res && res.verification_source ? `<span class="tag-pill tag-ok">${escapeHtml(res.verification_source)}</span>` : ""}
          ${res && res.low_confidence_warning ? `<span class="tag-pill tag-warn">Sát ngưỡng</span>` : ""}
        </div>
        <div class="multi-q-controls">
          <select class="multi-mode-select" data-idx="${it.index}" aria-label="Đổi dạng câu hỏi" ${isSolving ? "disabled" : ""}>
            <option value="single_choice" ${it.question_mode === "single_choice" ? "selected" : ""}>Chọn 1 đáp án</option>
            <option value="multi_choice" ${it.question_mode === "multi_choice" ? "selected" : ""}>Chọn nhiều đáp án</option>
            <option value="true_false" ${it.question_mode === "true_false" ? "selected" : ""}>Đúng / Sai</option>
          </select>
          <button type="button" class="btn btn-secondary btn-sm multi-edit-toggle-btn" data-idx="${it.index}" ${isSolving ? "disabled" : ""}>${it.editing ? "Đóng sửa" : "✏️ Sửa nhanh"}</button>
          <button type="button" class="btn btn-secondary btn-sm multi-resolve-btn" data-idx="${it.index}" ${isSolving ? "disabled" : ""}>↻ Giải lại câu này</button>
        </div>
      </div>

      ${
        isSolving
          ? `
        <div class="card-loading-overlay">
          <div class="loading-box">
            <span class="spinner" aria-hidden="true"></span>
            <div class="loading-title">Đang cập nhật &amp; suy luận lại ${escapeHtml(it.id)}...</div>
          </div>
        </div>
      `
          : ""
      }

      <div class="multi-card-body">
        ${inlineEditorHtml}
        <div class="multi-q-text">${formatMathHtml(it.question)}</div>

        <div class="multi-options-list">
          ${renderOptionScoreRows(it.options, selOpts, optScores)}
        </div>

        ${
          res
            ? `
          <div class="multi-card-reason">
            <strong>Giải thích ngắn:</strong> ${formatMathHtml(res.reasoning)}
            <div class="feedback-bar" style="margin-top:8px;">
              <button type="button" class="btn btn-secondary btn-sm multi-fb-save" data-idx="${it.index}">✓ Lưu kinh nghiệm từ khóa</button>
              <button type="button" class="btn btn-danger-outline btn-sm multi-fb-wrong" data-idx="${it.index}">⚑ Đánh dấu sai</button>
              <span class="feedback-status" id="multiFbStatus_${it.index}"></span>
            </div>
          </div>
          <details class="evidence-details">
            <summary>Xem bằng chứng tài liệu (Top RAG — ${(res.citations || []).length} đoạn ngữ cảnh)</summary>
            <div class="citations-list">${renderCitationsHTML(res.citations)}</div>
          </details>
        `
            : ""
        }
      </div>
    </article>
  `;
}

function updateSingleMultiCardDOM(idx) {
  const it = multiItems[idx];
  if (!it) return;
  const oldCard = document.getElementById(`multiCard_${idx}`);
  if (oldCard) {
    oldCard.outerHTML = renderSingleMultiCardHTML(it);
    bindMultiCardEventsForIndex(idx);
  }
  // Cập nhật nhanh thanh tiến độ & dải đáp án tổng hợp
  const total = multiItems.length;
  const doneCount = multiItems.filter((x) => x.status === "done").length;
  const solvingItem = multiItems.find((x) => x.status === "solving");
  const pct = total ? Math.round((doneCount / total) * 100) : 0;
  document.getElementById("multiProgressFill").style.width = `${pct}%`;
  const progLabel = document.getElementById("multiProgressLabel");
  if (solvingItem) {
    progLabel.textContent = `Đang giải ${doneCount + 1} / ${total} câu (${solvingItem.id})...`;
  } else if (doneCount === total && total > 0) {
    progLabel.textContent = `✓ Đã hoàn tất giải toàn bộ ${total} / ${total} câu hỏi!`;
  } else {
    progLabel.textContent = `Đã giải ${doneCount} / ${total} câu hỏi.`;
  }

  const pill = document.querySelector(`[data-scroll-card="${idx}"]`);
  if (pill) {
    const ans = it.result ? it.result.predicted_answer || it.result.answer : it.status === "solving" ? "..." : "—";
    pill.classList.toggle("done", it.status === "done");
    pill.classList.toggle("solving", it.status === "solving");
    pill.innerHTML = `${escapeHtml(it.id)}: <span>${escapeHtml(ans)}</span>`;
  }
}

function bindMultiCardEvents() {
  multiItems.forEach((it) => bindMultiCardEventsForIndex(it.index));
}

function bindMultiCardEventsForIndex(idx) {
  const card = document.getElementById(`multiCard_${idx}`);
  if (!card) return;
  const sel = card.querySelector(".multi-mode-select");
  if (sel) {
    sel.addEventListener("change", () => {
      multiItems[idx].question_mode = sel.value;
      if (multiItems[idx].editing) {
        updateSingleMultiCardDOM(idx);
      }
    });
  }
  const btnEditToggle = card.querySelector(".multi-edit-toggle-btn");
  if (btnEditToggle) {
    btnEditToggle.addEventListener("click", () => {
      multiItems[idx].editing = !multiItems[idx].editing;
      updateSingleMultiCardDOM(idx);
    });
  }
  const btnCancelEdit = card.querySelector(".multi-cancel-edit-btn");
  if (btnCancelEdit) {
    btnCancelEdit.addEventListener("click", () => {
      multiItems[idx].editing = false;
      updateSingleMultiCardDOM(idx);
    });
  }
  const btnSaveResolve = card.querySelector(".multi-save-resolve-btn");
  if (btnSaveResolve) {
    btnSaveResolve.addEventListener("click", async () => {
      const qEl = card.querySelector(".multi-edit-q");
      const newQ = qEl ? qEl.value.trim() : multiItems[idx].question;
      const newOpts = {};
      card.querySelectorAll(".multi-edit-opt").forEach((ta) => {
        const val = ta.value.trim();
        if (val) newOpts[ta.dataset.letter] = val;
      });
      const isTF = multiItems[idx].question_mode === "true_false";
      if (!newQ || !newOpts.A || !newOpts.B || (!isTF && (!newOpts.C || !newOpts.D))) {
        alert("Vui lòng nhập đủ câu hỏi và các phương án cho thẻ này!");
        return;
      }
      multiItems[idx].question = newQ;
      multiItems[idx].options = newOpts;
      multiItems[idx].editing = false;
      await solveOneMultiQuestion(idx);
    });
  }
  const btnResolve = card.querySelector(".multi-resolve-btn");
  if (btnResolve) {
    btnResolve.addEventListener("click", () => solveOneMultiQuestion(idx));
  }
  const btnSave = card.querySelector(".multi-fb-save");
  if (btnSave) {
    btnSave.addEventListener("click", () => {
      const it = multiItems[idx];
      if (!it.result) return;
      const cids = (it.result.citations || []).map((c) => c.chunk_id).filter((id) => Number(id) >= 0);
      sendFeedbackRequest(
        "confirm_keywords",
        {
          question: it.question,
          options: it.options,
          predicted_answer: it.result.predicted_answer || it.result.answer,
          selected_options: it.result.selected_options || [it.result.answer],
          question_mode: it.result.question_mode,
          retrieved_chunk_ids: cids,
        },
        document.getElementById(`multiFbStatus_${idx}`)
      );
    });
  }
  const btnWrong = card.querySelector(".multi-fb-wrong");
  if (btnWrong) {
    btnWrong.addEventListener("click", () => {
      const it = multiItems[idx];
      if (!it.result) return;
      const cids = (it.result.citations || []).map((c) => c.chunk_id).filter((id) => Number(id) >= 0);
      sendFeedbackRequest(
        "flag_wrong",
        {
          question: it.question,
          options: it.options,
          predicted_answer: it.result.predicted_answer || it.result.answer,
          selected_options: it.result.selected_options || [it.result.answer],
          question_mode: it.result.question_mode,
          retrieved_chunk_ids: cids,
          note: `Đánh dấu sai từ thẻ ${it.id} trên Tab 1`,
        },
        document.getElementById(`multiFbStatus_${idx}`)
      );
    });
  }
}

async function solveOneMultiQuestion(idx, activeToken = null) {
  const it = multiItems[idx];
  if (!it) return;
  it.status = "solving";
  it.error = null;
  updateSingleMultiCardDOM(idx);

  try {
    const mode = document.getElementById("modeSelect").value;
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: it.question,
        options: it.options,
        mode,
        question_mode: it.question_mode,
      }),
    });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    if (activeToken !== null && activeToken !== multiSolveToken) return;
    it.result = data;
    it.question_mode = data.question_mode || it.question_mode;
    it.status = "done";
  } catch (err) {
    if (activeToken !== null && activeToken !== multiSolveToken) return;
    it.status = "error";
    it.error = err.message;
  }
  updateSingleMultiCardDOM(idx);
}

async function solveAllMultiQuestions() {
  const myToken = ++multiSolveToken;
  for (let i = 0; i < multiItems.length; i++) {
    if (myToken !== multiSolveToken) return;
    await solveOneMultiQuestion(i, myToken);
  }
  refreshHealth();
}

document.getElementById("multiSolveAllBtn").addEventListener("click", solveAllMultiQuestions);
document.getElementById("multiBackToSingleBtn").addEventListener("click", () => {
  exitMultiWorkspace();
  resetUnifiedInput();
});

document.getElementById("multiCopySummaryBtn").addEventListener("click", async () => {
  if (!multiItems.length) return;
  const text = multiItems
    .map((it) => `${it.id}: ${it.result ? it.result.predicted_answer || it.result.answer : "Chưa giải"}`)
    .join(" | ");
  try {
    await navigator.clipboard.writeText(text);
    const btn = document.getElementById("multiCopySummaryBtn");
    const orig = btn.textContent;
    btn.textContent = "✓ Đã Copy bảng đáp án!";
    setTimeout(() => (btn.textContent = orig), 1500);
  } catch (e) {
    prompt("Copy bảng đáp án:", text);
  }
});

function csvEscapeCell(val) {
  const s = String(val ?? "");
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

document.getElementById("multiExportCsvBtn").addEventListener("click", () => {
  if (!multiItems.length) return;
  const lines = ["id,answer"];
  multiItems.forEach((it) => {
    const ans = it.result ? it.result.predicted_answer || it.result.answer : "";
    lines.push(`${csvEscapeCell(it.id)},${csvEscapeCell(ans)}`);
  });
  triggerDownload(lines.join("\n") + "\n", "submission.csv", "text/csv;charset=utf-8");
});

document.getElementById("multiExportJsonBtn").addEventListener("click", () => {
  if (!multiItems.length) return;
  const payload = multiItems.map((it) => ({
    id: it.id,
    question: it.question,
    options: it.options,
    question_mode: it.question_mode,
    predicted_answer: it.result ? it.result.predicted_answer || it.result.answer : null,
    selected_options: it.result ? it.result.selected_options : [],
    option_scores: it.result ? it.result.option_scores : {},
    reasoning: it.result ? it.result.reasoning : "",
  }));
  triggerDownload(JSON.stringify(payload, null, 2), "submission.json", "application/json");
});

// =============================================================================
// 6. TAB 2: TRỢ LÝ KỸ THUẬT DOANH NGHIỆP (POST /api/chat)
// =============================================================================
const chatInput = document.getElementById("chatInput");
const chatMessages = document.getElementById("chatMessages");

document.querySelectorAll("[data-chat]").forEach((btn) => {
  btn.addEventListener("click", () => {
    chatInput.value = btn.dataset.chat;
    chatInput.focus();
  });
});

async function sendEnterpriseChat() {
  const q = chatInput.value.trim();
  if (q.length < 3) return;

  const btn = document.getElementById("chatSendBtn");
  btn.disabled = true;
  btn.textContent = "Đang tra cứu...";

  chatMessages.insertAdjacentHTML(
    "beforeend",
    `<div class="chat-msg user"><div class="chat-role">Kỹ sư vận hành</div><div class="chat-body">${escapeHtml(q)}</div></div>`
  );
  chatInput.value = "";
  chatMessages.scrollTop = chatMessages.scrollHeight;

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q, max_tokens: 640 }),
    });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();

    const groundBadge = data.grounded
      ? `<span class="badge-ok">Có căn cứ tài liệu (Rerank ${Number(data.retrieval_confidence).toFixed(3)})</span>`
      : `<span class="badge-fail">Độ khớp thấp — cần đối chiếu thêm</span>`;
    chatMessages.insertAdjacentHTML(
      "beforeend",
      `<div class="chat-msg assistant">
         <div class="chat-role"><span>Trợ lý A4I NovaFlare (${escapeHtml(data.llm_backend)})</span>${groundBadge}</div>
         <div class="chat-body">${renderSafeMarkdown(data.answer_text)}</div>
       </div>`
    );
    chatMessages.scrollTop = chatMessages.scrollHeight;
    document.getElementById("chatLatencyBadge").textContent =
      `Tổng: ${(data.latency_ms / 1000).toFixed(2)}s (Ret: ${Math.round(data.retrieval_ms)}ms | LLM: ${Math.round(data.llm_ms)}ms)`;
    document.getElementById("chatCitationsList").innerHTML = renderCitationsHTML(data.citations);
    refreshHealth();
  } catch (err) {
    chatMessages.insertAdjacentHTML(
      "beforeend",
      `<div class="chat-msg assistant"><div class="chat-role">Lỗi hệ thống</div><div class="chat-body">${escapeHtml(err.message)}</div></div>`
    );
  } finally {
    btn.disabled = false;
    btn.textContent = "Hỏi Trợ Lý";
  }
}

document.getElementById("chatSendBtn").addEventListener("click", sendEnterpriseChat);
chatInput.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    e.preventDefault();
    sendEnterpriseChat();
  }
});

// =============================================================================
// 7. TAB 3: CHẤM ĐỀ ĐA ĐỊNH DẠNG & XUẤT submission.csv
// =============================================================================
document.getElementById("runBatchBtn").addEventListener("click", async () => {
  const fileInput = document.getElementById("batchFileInput");
  if (!fileInput.files.length) {
    alert("Vui lòng chọn file đề thi (.docx, .pdf, .json, .jsonl, .csv, .tsv hoặc .xlsx)!");
    return;
  }

  const runBtn = document.getElementById("runBatchBtn");
  runBtn.disabled = true;
  runBtn.textContent = "Đang chấm bộ đề...";

  try {
    const formData = new FormData();
    formData.append("file", fileInput.files[0]);
    formData.append("mode", document.getElementById("batchModeSelect").value);

    const res = await fetch("/api/predict_upload", { method: "POST", body: formData });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    latestBatchOutput = data;

    const summaryEl = document.getElementById("batchSummary");
    summaryEl.classList.remove("hidden");
    const accStr =
      data.accuracy_percent !== null
        ? `Độ chính xác: <strong>${data.accuracy_percent}% (${data.correct}/${data.graded_questions})</strong> • `
        : "";
    summaryEl.innerHTML =
      `${accStr}Tệp: <strong>${escapeHtml(data.filename || "")}</strong> • ` +
      `Tổng câu: <strong>${data.total_questions}</strong> • ` +
      `Backend: <strong>${escapeHtml(data.llm_backend)} (batch=${data.batch_size_used})</strong> • ` +
      `Tổng thời gian: <strong>${data.total_time_sec}s</strong> (${data.avg_time_per_question_sec}s/câu)`;

    const counts = { A: 0, B: 0, C: 0, D: 0 };
    (data.results || []).forEach((r) => {
      (r.selected_options || [r.answer]).forEach((k) => {
        if (counts[k] !== undefined) counts[k]++;
      });
    });
    const total = Math.max(data.total_questions || 1, 1);
    const distWrap = document.getElementById("batchDistWrap");
    distWrap.classList.remove("hidden");
    distWrap.innerHTML = ["A", "B", "C", "D"]
      .map((k) => {
        const pct = Math.min(100, Math.round((counts[k] / total) * 100));
        return `
          <div class="dist-card">
            <div class="dist-head"><span>Phương án ${k}</span><span>${counts[k]} (${pct}%)</span></div>
            <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
          </div>
        `;
      })
      .join("");

    document.getElementById("batchTableWrap").innerHTML = `
      <table>
        <thead>
          <tr>
            <th>ID</th>
            <th>Dạng câu</th>
            <th>Dự đoán</th>
            <th>Đáp án chuẩn</th>
            <th>Kết quả</th>
            <th>Giải thích ngắn</th>
            <th>Thời gian</th>
          </tr>
        </thead>
        <tbody>
          ${data.results
            .map(
              (r) => `
            <tr>
              <td>${escapeHtml(r.id)}</td>
              <td>${escapeHtml(QMODE_LABELS[r.question_mode] || r.question_mode || "1 đáp án")}</td>
              <td><strong>${escapeHtml(r.predicted_answer || r.answer)}</strong></td>
              <td>${escapeHtml(r.gold_answer || "-")}</td>
              <td class="${r.is_correct === true ? "badge-ok" : r.is_correct === false ? "badge-fail" : ""}">
                ${r.is_correct === true ? "ĐÚNG" : r.is_correct === false ? "SAI" : "Hợp lệ"}
              </td>
              <td>${formatMathHtml(r.reasoning)}</td>
              <td>${r.latency_sec}s</td>
            </tr>
          `
            )
            .join("")}
        </tbody>
      </table>
    `;

    document.getElementById("downloadCsvBtn").classList.remove("hidden");
    document.getElementById("downloadBatchBtn").classList.remove("hidden");
    refreshHealth();
  } catch (err) {
    alert("Lỗi chấm hàng loạt: " + err.message);
  } finally {
    runBtn.disabled = false;
    runBtn.textContent = "Chạy Chấm & Tạo Bài Nộp";
  }
});

function triggerDownload(content, filename, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

document.getElementById("downloadCsvBtn").addEventListener("click", () => {
  if (!latestBatchOutput || !latestBatchOutput.submission_csv) return;
  triggerDownload(latestBatchOutput.submission_csv, "submission.csv", "text/csv;charset=utf-8");
});

document.getElementById("downloadBatchBtn").addEventListener("click", () => {
  if (!latestBatchOutput) return;
  const cleanJson = (latestBatchOutput.results || []).map((r) => ({
    id: r.id,
    answer: r.predicted_answer || r.answer,
    question_mode: r.question_mode,
    selected_options: r.selected_options,
    reasoning: r.reasoning,
  }));
  triggerDownload(JSON.stringify(cleanJson, null, 2), "submission.json", "application/json");
});

// =============================================================================
// 8. TAB 4: KHO TRI THỨC & UPLOAD PDF
// =============================================================================
async function loadDocumentsCatalog() {
  const container = document.getElementById("docsContainer");
  try {
    const res = await fetch("/api/documents");
    const data = await res.json();
    const docs = data.documents || [];
    container.innerHTML = docs
      .map(
        (d) => `
        <div class="doc-item">
          <strong>${escapeHtml(d.relative_path)}</strong> (${d.size_mb} MB • ${escapeHtml((d.format || "").toUpperCase())})
          <div style="font-size:0.84rem;color:var(--muted);margin-top:4px;">
            Tổng số trang: <strong>${d.total_pages}</strong> (Chữ gốc: ${d.native_text_pages} | Scan/Ảnh: ${d.scanned_or_image_pages}) •
            Ký tự: ${Number(d.total_characters || 0).toLocaleString()} •
            Pipeline: <code>${escapeHtml(d.recommended_pipeline)}</code>
          </div>
        </div>
      `
      )
      .join("");
  } catch (err) {
    container.textContent = "Không thể tải danh mục tài liệu: " + err.message;
  }
}

document.getElementById("refreshDocsBtn").addEventListener("click", loadDocumentsCatalog);

document.getElementById("uploadDocBtn").addEventListener("click", async () => {
  const inp = document.getElementById("docUploadInput");
  if (!inp.files.length) {
    alert("Vui lòng chọn tệp tài liệu (.pdf, .docx, .md hoặc .txt)!");
    return;
  }
  const btn = document.getElementById("uploadDocBtn");
  const msg = document.getElementById("uploadStatusMsg");
  btn.disabled = true;
  btn.textContent = "Đang xử lý & lập chỉ mục...";
  try {
    const fd = new FormData();
    fd.append("file", inp.files[0]);
    fd.append("auto_reindex", document.getElementById("autoReindexChk").checked ? "true" : "false");
    const res = await fetch("/api/upload_document", { method: "POST", body: fd });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    msg.classList.remove("hidden");
    const extra = data.reindex?.ingest
      ? ` • Tổng chỉ mục mới: ${data.reindex.ingest.num_chunks} chunks (${data.reindex.ingest.elapsed_seconds}s)`
      : "";
    msg.textContent = `Đã nạp thành công '${data.filename}' (${data.size_kb} KB)${extra}`;
    loadDocumentsCatalog();
    refreshHealth();
  } catch (err) {
    alert("Lỗi tải tài liệu: " + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Tải Lên & Cập Nhật Kho Tri Thức";
  }
});

document.getElementById("reingestBtn").addEventListener("click", async () => {
  const btn = document.getElementById("reingestBtn");
  const msg = document.getElementById("uploadStatusMsg");
  btn.disabled = true;
  btn.textContent = "Đang tái lập chỉ mục...";
  try {
    const res = await fetch("/api/ingest", { method: "POST" });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    msg.classList.remove("hidden");
    msg.textContent = `Tái lập chỉ mục thành công: ${data.ingest.num_chunks} chunks trong ${data.ingest.elapsed_seconds}s!`;
    loadDocumentsCatalog();
    refreshHealth();
  } catch (err) {
    alert("Lỗi tái lập chỉ mục: " + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Tái Lập Chỉ Mục Toàn Bộ (Re-Ingest)";
  }
});

// =============================================================================
// 9. TAB 5: HỆ THỐNG & CHỐT DOCKER
// =============================================================================
async function loadSystemAudit() {
  try {
    const res = await fetch("/api/system_audit");
    const data = await res.json();
    const pb = data.parameter_budget || {};
    const md = data.measured_disk_params || {};
    const hw = data.hardware_profile || {};
    const violations = data.forbidden_api_violations || [];
    const stray = data.stray_unused_ggufs || [];

    document.getElementById("auditOverviewBox").innerHTML = `
      <div class="kpi-tile">
        <div class="kpi-label">Ngân sách Tham số (Chuẩn HF / Đo đĩa GGUF)</div>
        <div class="kpi-val badge-ok">${pb.total_system_billion}B / ${md.measured_runtime_dual_billion || pb.total_system_billion}B &le; 7.0B</div>
        <div class="kpi-sub">vLLM 1-engine A30/L40S: ${md.measured_runtime_vllm_single_billion || 5.158}B • 100% MIT/Apache-2.0</div>
      </div>
      <div class="kpi-tile">
        <div class="kpi-label">An toàn Offline &amp; Vệ sinh Trọng số</div>
        <div class="kpi-val ${violations.length === 0 && stray.length === 0 ? "badge-ok" : "badge-fail"}">
          ${violations.length} Cloud API • ${stray.length} GGUF thừa
        </div>
        <div class="kpi-sub">OFFLINE_MODE=${data.offline_mode ? "1" : "0"} • vectors.pt GPU: ${data.assets?.vectors_pt_ready ? "CÓ" : "CHƯA"}</div>
      </div>
      <div class="kpi-tile">
        <div class="kpi-label">Phần cứng phát hiện (AutoHardwareRuntime)</div>
        <div class="kpi-val">${escapeHtml(hw.gpu_name || "CPU")}</div>
        <div class="kpi-sub">OS=${escapeHtml(hw.os_name)} • CC=${escapeHtml(hw.compute_capability)} • Tier=${escapeHtml(hw.tier)}</div>
      </div>
      <div class="kpi-tile">
        <div class="kpi-label">Trạng thái Docker Image Ready</div>
        <div class="kpi-val badge-ok">Dockerfile + Dockerfile.vllm</div>
        <div class="kpi-sub">HF BF16 vLLM: ${data.assets?.hf_bf16_vllm_ready ? "Sẵn sàng" : "Chạy --include-hf-bf16 trên máy Linux"}</div>
      </div>
    `;

    const flags = data.stage_b_features || {};
    const flagMap = [
      ["Contextual Retrieval (0-LLM-Cost)", flags.contextual_retrieval],
      ["Query Decomposition & Option-Aware", flags.query_decomposition],
      ["Neighbor Chunk Expansion (±1)", flags.neighbor_expansion],
      ["Question-Type & Mode Router", flags.question_type_router],
      ["Clean Rerank (Single-Choice)", !flags.rerank_use_options],
      ["Per-Option Binary Scoring (Multi-Select)", true],
      ["Keyword-to-Chunk Trace (0 Answer Cache)", true],
    ];
    document.getElementById("stageBFlagsBox").innerHTML = flagMap
      .map(([lbl, on]) => `<span class="tag-pill ${on ? "tag-ok" : ""}">${on ? "✓" : "○"} ${escapeHtml(lbl)}</span>`)
      .join("");

    const cert = data.audit_certificate;
    const certBox = document.getElementById("auditCertBox");
    if (cert && cert.checks) {
      certBox.innerHTML = cert.checks
        .map(
          (c) => `
          <div class="cert-row">
            <span>${escapeHtml(c.step)}</span>
            <span class="${c.passed ? "badge-ok" : "badge-fail"}">${c.passed ? "PASS" : "FAIL"} (${c.elapsed_sec}s)</span>
          </div>
        `
        )
        .join("");
    } else {
      certBox.innerHTML = `<div class="empty-state">Chưa chạy scripts/run_full_audit.py.</div>`;
    }

    const targets = data.vram_targets || [];
    document.getElementById("vramTargetsList").innerHTML = targets
      .map((t) => {
        const pct = Math.min(100, Math.round((t.used_gb / Math.max(t.cap_gb, 1)) * 100));
        return `
          <div class="target-row">
            <div class="dist-head">
              <span>${escapeHtml(t.target)} (${escapeHtml(t.backend)})</span>
              <span>${t.used_gb} / ${t.cap_gb} GB (${pct}%)</span>
            </div>
            <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
          </div>
        `;
      })
      .join("");
  } catch (err) {
    document.getElementById("auditOverviewBox").textContent = "Lỗi nạp kiểm toán: " + err.message;
  }
}

document.getElementById("refreshAuditBtn").addEventListener("click", loadSystemAudit);

document.querySelectorAll(".copy-btn").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const txt = btn.dataset.copy || "";
    try {
      await navigator.clipboard.writeText(txt);
      const orig = btn.textContent;
      btn.textContent = "Đã Copy!";
      setTimeout(() => (btn.textContent = orig), 1200);
    } catch (e) {
      alert("Lệnh:\n" + txt);
    }
  });
});

// Khởi động lần đầu (chế độ thi tối giản chỉ nạp health)
refreshHealth();
