const {
  Document, Packer, Paragraph, TextRun, ImageRun,
  AlignmentType, PageBreak
} = require('docx');
const fs = require('fs');

const FONT = "Times New Roman";
const SIZE = 24;
const DOUBLE_SPACE = { line: 480, lineRule: "auto" };
const MARGINS = { top: 1440, right: 1440, bottom: 1440, left: 1440 };
const PAGE = { size: { width: 12240, height: 15840 }, margin: MARGINS };

const CLASS = "CS-570: Machine Learning";
const ASSIGNMENT = "7-3 Activity: Gradient Descent Algorithm";
const STUDENT = "Anthony Lewandowski";
const DUE = "November 8, 2026";

const FILE_NAME = ASSIGNMENT
  .replace(/\s*:\s*/g, " - ")
  .replace(/[\\/*?"<>|]/g, "")
  .replace(/\s+/g, " ")
  .trim()
  .replace(/[. ]+$/, "") + ".docx";

function bodyPara(text) {
  return new Paragraph({
    children: [new TextRun({ text, font: FONT, size: SIZE })],
    spacing: DOUBLE_SPACE,
    indent: { firstLine: 720 },
  });
}

// paragraph that opens with an italic run (used for sub-topic lead-ins)
function leadPara(italicLead, rest) {
  return new Paragraph({
    children: [
      new TextRun({ text: italicLead, font: FONT, size: SIZE, italics: true }),
      new TextRun({ text: rest, font: FONT, size: SIZE }),
    ],
    spacing: DOUBLE_SPACE,
    indent: { firstLine: 720 },
  });
}

function headerPara(text) {
  return new Paragraph({
    children: [new TextRun({ text, font: FONT, size: SIZE, bold: true })],
    alignment: AlignmentType.CENTER,
    spacing: DOUBLE_SPACE,
    keepNext: true,
  });
}

function coverLine(text) {
  return new Paragraph({
    children: [new TextRun({ text, font: FONT, size: SIZE })],
    alignment: AlignmentType.CENTER,
    spacing: DOUBLE_SPACE,
  });
}

function blankLine() {
  return new Paragraph({
    children: [new TextRun({ text: "", font: FONT, size: SIZE })],
    spacing: DOUBLE_SPACE,
  });
}

// ---- APA 7 figure: bold number, italic title, then the image ----
function figure(num, title, file, width, height) {
  return [
    new Paragraph({
      children: [new TextRun({ text: `Figure ${num}`, font: FONT, size: SIZE, bold: true })],
      spacing: { line: 240, lineRule: "auto", before: 160 },
      keepNext: true,
    }),
    new Paragraph({
      children: [new TextRun({ text: title, font: FONT, size: SIZE, italics: true })],
      spacing: { line: 240, lineRule: "auto", after: 100 },
      keepNext: true,
    }),
    new Paragraph({
      children: [new ImageRun({
        data: fs.readFileSync(file),
        transformation: { width, height },
      })],
      alignment: AlignmentType.CENTER,
      spacing: { line: 240, lineRule: "auto", after: 240 },
    }),
  ];
}

const body = [];
const P = (t) => body.push(bodyPara(t));
const L = (i, t) => body.push(leadPara(i, t));
const H = (t) => body.push(headerPara(t));

require('./report_body.js')(P, L, H);

// ───────────────────────── References ─────────────────────────
body.push(new Paragraph({ children: [new PageBreak()], spacing: DOUBLE_SPACE }));
H("References");
const refs = [
  "Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. Journal of Machine Learning Research, 13, 281-305.",
  "Bottou, L. (2010). Large-scale machine learning with stochastic gradient descent. In Y. Lechevallier & G. Saporta (Eds.), Proceedings of COMPSTAT'2010 (pp. 177-186). Physica-Verlag. https://doi.org/10.1007/978-3-7908-2604-3_16",
  "LeCun, Y., Bottou, L., Orr, G. B., & Muller, K.-R. (1998). Efficient BackProp. In G. B. Orr & K.-R. Muller (Eds.), Neural networks: Tricks of the trade (pp. 9-50). Springer. https://doi.org/10.1007/3-540-49430-8_2",
  "Minsky, M., & Papert, S. (1969). Perceptrons: An introduction to computational geometry. MIT Press.",
  "Rosenblatt, F. (1958). The perceptron: A probabilistic model for information storage and organization in the brain. Psychological Review, 65(6), 386-408. https://doi.org/10.1037/h0042519",
  "Ruder, S. (2016). An overview of gradient descent optimization algorithms. arXiv. https://arxiv.org/abs/1609.04747",
  "Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. Nature, 323(6088), 533-536. https://doi.org/10.1038/323533a0",
];
for (const r of refs) {
  body.push(new Paragraph({
    children: [new TextRun({ text: r, font: FONT, size: SIZE })],
    spacing: DOUBLE_SPACE,
    indent: { left: 720, hanging: 720 },
  }));
}

// ───────────────────────── Appendix ─────────────────────────
body.push(new Paragraph({ children: [new PageBreak()], spacing: DOUBLE_SPACE }));
H("Appendix");
body.push(new Paragraph({
  children: [new TextRun({ text: "Code Screenshots and Data Visualizations", font: FONT, size: SIZE, bold: true })],
  alignment: AlignmentType.CENTER,
  spacing: DOUBLE_SPACE,
  keepNext: true,
}));

const figs = [
  [1, "The perceptron, the linear activation function, and the error functions.", "code1_perceptron.png", 520, 378],
  [2, "The batch gradient estimation function.", "code2_gradient.png", 560, 197],
  [3, "The batch gradient descent training loop.", "code3_descent.png", 540, 356],
  [4, "Brute force cost by step size and weight range, and the growth of the search space.", "fig1_brute_force.png", 600, 226],
  [5, "Gradient descent stalls at an MSE of 0.25 on XOR because the classes are not linearly separable.", "fig5_xor.png", 600, 216],
  [6, "Guesses needed and MSE achieved across ten calls to find_weights_using_random_search().", "fig2_random_search.png", 600, 226],
  [7, "Batch gradient descent loss curves and epochs to convergence by learning rate.", "fig3_gradient_descent.png", 600, 225],
  [8, "The loss surface with the descent path, and the three weights converging at a learning rate of 0.1.", "fig4_loss_surface.png", 600, 232],
  [9, "Full training set evaluations required by each training method.", "fig6_method_comparison.png", 600, 298],
];
for (const [n, t, f, w, h] of figs) body.push(...figure(n, t, f, w, h));

const doc = new Document({
  sections: [
    {
      properties: { page: PAGE },
      children: [
        blankLine(), blankLine(), blankLine(), blankLine(), blankLine(),
        coverLine(CLASS),
        coverLine(ASSIGNMENT),
        coverLine(STUDENT),
        coverLine(DUE),
      ],
    },
    { properties: { page: PAGE }, children: body },
  ],
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync(FILE_NAME, buf);
  console.log(`Done: ${FILE_NAME}`);
});
