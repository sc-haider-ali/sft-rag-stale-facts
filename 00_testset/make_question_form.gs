/**
 * PIEAS-QA — builds the "Question Form" in the Google account that runs it.
 *
 * How to use (about 2 minutes):
 *   1. Sign in to the Google account that should own the form.
 *   2. Open https://script.google.com and click "New project".
 *   3. Delete the sample code, paste this whole file, and click Save.
 *   4. Choose the function "makeQuestionForm" at the top and click Run.
 *   5. Allow the permissions it asks for (it only creates a form in your Drive).
 *   6. Open "Execution log": it prints the edit link and the link to send helpers.
 *
 * Running it again makes a second, separate form. Delete extra copies in Drive.
 * Matches docs/test_set_form_mockup.pdf and MASTER_PLAN.md section 11.
 */

var TOPICS = [
  {
    name: 'Admissions',
    example: '"What is the last date to apply for BS programmes at PIEAS for Fall 2026?" → "15 July 2026"',
    numberHint: 'seats, marks, a date or a percentage'
  },
  {
    name: 'Fees',
    example: '"What is the one-time hostel security deposit for new BS students for Fall 2026?" → "Rs. 12,345"',
    numberHint: 'a fee, a charge or a deadline'
  },
  {
    name: 'Hostel',
    example: '"What time must BS students be back in the PIEAS hostel at night in 2026?" → "10:30 pm"',
    numberHint: 'a time, a charge or a number of students per room'
  },
  {
    name: 'Curriculum',
    example: '"How many credit hours are needed to graduate from BS CIS at PIEAS?" → "136 credit hours"',
    numberHint: 'credit hours, semesters or a minimum grade'
  },
  {
    name: 'Placements',
    example: '"In which month does PIEAS hold its annual job fair?" → "March"',
    numberHint: 'a month, a date or a number of companies'
  }
];

var OTHER_REQUIRED = 5;   // "Any other PIEAS question": 1–5 required
var OTHER_TOTAL = 10;     //                               6–10 optional
var NOANSWER_REQUIRED = 2;
var NOANSWER_TOTAL = 3;

var DESCRIPTION = [
  'Thanks for helping! Write questions a student might ask about PIEAS, and the answer from an OFFICIAL PIEAS page or PDF.',
  '',
  'You write: 2 questions for each of 5 topics, 5–10 "any other PIEAS" questions, and 2–3 questions with no answer on the website. About 3 hours in total.',
  '',
  'Your work saves automatically while you are signed in to Google, so you can stop and come back later. Press Submit ONCE at the end. You can still edit afterwards with the link in your confirmation email.',
  '',
  'Rules:',
  '1. No AI. No ChatGPT, Gemini, Claude, or "Help me write". Not even for grammar.',
  '2. One fact per question, in your own words. Don\'t copy the website\'s sentence into the question.',
  '3. Name the programme and the year in the question (e.g. "BS CIS, Fall 2026").',
  '4. Paste the link, and copy-paste the line from the page that has the answer.',
  '5. Keep your questions private. Don\'t share them in group chats or anywhere online.',
  '',
  'The examples in this form are made up. Don\'t copy their numbers.'
].join('\n');

function makeQuestionForm() {
  var form = FormApp.create('PIEAS-QA — Question Form');
  form.setDescription(DESCRIPTION);
  form.setProgressBar(true);
  form.setAllowResponseEdits(true);
  form.setShowLinkToRespondAgain(false);
  form.setConfirmationMessage(
    'Thank you! Your questions have been recorded. ' +
    'Use the "Edit response" link in your email if you want to fix or add something.');

  // Collect verified emails (newer API), or plain emails on older accounts.
  try {
    form.setEmailCollectionType(FormApp.EmailCollectionType.VERIFIED);
  } catch (e) {
    form.setCollectEmail(true);
  }
  // One response per person (needs respondents to sign in to Google).
  try {
    form.setLimitOneResponsePerUser(true);
  } catch (e) {
    Logger.log('Could not limit to one response: ' + e);
  }

  // Sections 1–5: one per topic, 2 questions each.
  TOPICS.forEach(function (t, i) {
    form.addPageBreakItem()
      .setTitle(t.name + ' — 2 questions')
      .setHelpText(
        'At least ONE of the two should have a number in the answer (' + t.numberHint + ').\n\n' +
        'Example: ' + t.example);
    addAnswerableBlock(form, t.name + ' ' + 1, true);
    addAnswerableBlock(form, t.name + ' ' + 2, true);
  });

  // Section 6: any other PIEAS question.
  form.addPageBreakItem()
    .setTitle('Any other PIEAS question — 5 to 10')
    .setHelpText(
      'Anything else about PIEAS with an official answer: departments, scholarships, transport, ' +
      'library, contact offices. Questions 1–5 are required; 6–10 are optional. Numbers are welcome.\n\n' +
      'Example: "Which office at PIEAS handles scholarship applications for BS students?" → ' +
      '"The Financial Aid Office"');
  for (var k = 1; k <= OTHER_TOTAL; k++) {
    addAnswerableBlock(form, 'Other ' + k, k <= OTHER_REQUIRED);
  }

  // Section 7: questions with no answer on the website.
  form.addPageBreakItem()
    .setTitle('Questions with NO answer on the PIEAS website — 2 or 3')
    .setHelpText(
      'A real question a student would ask, where you SEARCHED and found no answer on any official ' +
      'PIEAS page. Not about the future, not a trick, not about a person. 2 required, 1 optional.\n\n' +
      'Example: "Do PIEAS hostels give a discount when two siblings live there at the same time?" ' +
      '(Use a question like this only if your own search finds nothing.)');
  for (var u = 1; u <= NOANSWER_TOTAL; u++) {
    var req = u <= NOANSWER_REQUIRED;
    var label = 'No-answer ' + u;
    form.addSectionHeaderItem().setTitle(label + (req ? '' : ' (optional)'));
    form.addParagraphTextItem().setTitle(label + ' — Question').setRequired(req);
    form.addParagraphTextItem()
      .setTitle(label + ' — Where did you look?')
      .setHelpText('List the pages and PDFs you checked.')
      .setRequired(req);
  }

  // Make sure the form accepts responses (newer accounts create forms unpublished).
  try {
    if (typeof form.setPublished === 'function') form.setPublished(true);
  } catch (e) {
    Logger.log('Could not publish automatically; click "Publish" in the form editor. ' + e);
  }
  form.setAcceptingResponses(true);

  Logger.log('EDIT this form (only you):   ' + form.getEditUrl());
  Logger.log('SEND this link to helpers:   ' + form.getPublishedUrl());
}

/** Four boxes for one answerable question. */
function addAnswerableBlock(form, label, required) {
  form.addSectionHeaderItem().setTitle(label + (required ? '' : ' (optional)'));
  form.addParagraphTextItem()
    .setTitle(label + ' — Question')
    .setRequired(required);
  form.addTextItem()
    .setTitle(label + ' — Answer')
    .setRequired(required);
  form.addTextItem()
    .setTitle(label + ' — Link to the official page or PDF')
    .setValidation(FormApp.createTextValidation()
      .setHelpText('Please paste a full link starting with https://')
      .requireTextIsUrl()
      .build())
    .setRequired(required);
  form.addParagraphTextItem()
    .setTitle(label + ' — Copy-paste the line that has the answer')
    .setRequired(required);
}
