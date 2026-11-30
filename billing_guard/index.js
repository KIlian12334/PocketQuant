'use strict';

const {CloudBillingClient} = require('@google-cloud/billing');

const billing = new CloudBillingClient();
const projectId = process.env.TARGET_PROJECT_ID || process.env.GOOGLE_CLOUD_PROJECT;
const projectName = `projects/${projectId}`;
const expectedBudgetId = process.env.EXPECTED_BUDGET_ID || '';
const expectedBillingAccountId = process.env.EXPECTED_BILLING_ACCOUNT_ID || '';
const expectedBudgetAmountEur = Number(
  process.env.EXPECTED_BUDGET_AMOUNT_EUR || '4',
);
// Budget reporting is delayed. Trip below the visible EUR 4 budget to leave
// headroom for costs already incurred but not yet reported.
const costLimitEur = Number(process.env.COST_LIMIT_EUR || '2.5');

function decodeNotification(event) {
  const message = event?.data?.message || event || {};
  const encoded = message.data || event?.data;
  const attributes = message.attributes || event?.attributes || {};
  if (!encoded || typeof encoded !== 'string') {
    throw new Error('Budget notification has no base64 data payload.');
  }
  return {
    attributes,
    payload: JSON.parse(Buffer.from(encoded, 'base64').toString('utf8')),
  };
}

function validateNotification(attributes, payload) {
  if (!projectId) {
    throw new Error('TARGET_PROJECT_ID is not configured.');
  }
  if (!Number.isFinite(costLimitEur) || costLimitEur <= 0) {
    throw new Error('COST_LIMIT_EUR must be a positive number.');
  }
  if (expectedBudgetId && attributes.budgetId !== expectedBudgetId) {
    throw new Error(`Unexpected budget ID: ${attributes.budgetId || 'missing'}`);
  }
  if (
    expectedBillingAccountId &&
    attributes.billingAccountId !== expectedBillingAccountId
  ) {
    throw new Error(
      `Unexpected billing account ID: ${attributes.billingAccountId || 'missing'}`,
    );
  }
  if (attributes.schemaVersion !== '1.0') {
    throw new Error(`Unexpected schema version: ${attributes.schemaVersion || 'missing'}`);
  }
  if (payload.currencyCode && payload.currencyCode !== 'EUR') {
    throw new Error(`Unexpected budget currency: ${payload.currencyCode}`);
  }
  if (payload.budgetDisplayName !== 'PocketQuant monthly ceiling EUR 4') {
    throw new Error(`Unexpected budget name: ${payload.budgetDisplayName || 'missing'}`);
  }
  if (Number(payload.budgetAmount) !== expectedBudgetAmountEur) {
    throw new Error(`Unexpected budget amount: ${payload.budgetAmount}`);
  }

  const intervalStart = new Date(payload.costIntervalStart);
  const now = new Date();
  if (
    Number.isNaN(intervalStart.getTime()) ||
    intervalStart.getUTCFullYear() !== now.getUTCFullYear() ||
    intervalStart.getUTCMonth() !== now.getUTCMonth()
  ) {
    throw new Error(`Unexpected cost interval: ${payload.costIntervalStart || 'missing'}`);
  }

  const costAmount = Number(payload.costAmount);
  if (!Number.isFinite(costAmount) || costAmount < 0) {
    throw new Error(`Invalid cost amount: ${payload.costAmount}`);
  }
  return costAmount;
}

exports.enforceCostLimit = async event => {
  let costAmount;
  try {
    const {attributes, payload} = decodeNotification(event);
    costAmount = validateNotification(attributes, payload);
  } catch (error) {
    console.error(JSON.stringify({
      action: 'reject-notification',
      error: error instanceof Error ? error.message : String(error),
      projectId,
    }));
    return;
  }

  console.log(JSON.stringify({
    action: costAmount >= costLimitEur ? 'disable-billing' : 'none',
    costAmount,
    costLimitEur,
    projectId,
  }));

  if (costAmount < costLimitEur) {
    return;
  }

  const [info] = await billing.getProjectBillingInfo({name: projectName});
  if (!info.billingEnabled) {
    console.log(`Billing is already disabled for ${projectName}.`);
    return;
  }

  await billing.updateProjectBillingInfo({
    name: projectName,
    resource: {billingAccountName: ''},
  });
  console.error(
    `Billing disabled for ${projectName} after reported cost reached EUR ${costAmount}.`,
  );
};

exports._test = {decodeNotification, validateNotification};
