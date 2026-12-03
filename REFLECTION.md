# Reflection — AI Support Agent

## Design decision — Loyalty discount calculations

I used the AgentCore Code Interpreter for the loyalty discounts because the order of the steps matters. Customers redeem points in blocks of 500, and points can cover up to 50% of the order. The tier discount comes off the remaining subtotal, and customers earn new points on what they actually pay. If the model gets one step wrong, the total can still look right.

I put those rules in Python so the same inputs give the same result. In Test 5, the total was $99.00, with 250 points left. Before building the code string, I convert the numeric inputs to int or float and quote the text values, so the model can't inject its own code into the sandbox. If the interpreter is unavailable, the fallback applies the tier discount and tells the customer their points weren't used.

## Challenge — Browser failure after deployment

The first time the browser ran was Test 6, after deploying to AgentCore Runtime, and the agent just said it had technical issues. I checked CloudWatch and found that the Node binary bundled with Playwright couldn't load libatomic.so.1.

The starter allowed playwright>=1.58.0, so uv had installed 1.65.3. I compared the Linux arm64 wheels for both versions. Version 1.65.3 bundles Node 26, which needs libatomic. Version 1.58.0 bundles Node 24, which runs in that environment. I pinned Playwright to 1.58.0 and redeployed. This time the browser returned the page title. I also pinned strands-agents-tools<0.9 because version 0.9.0 removed the browser tool.

## Production considerations — Refunds and catalog answers

The first thing I'd fix before production is who can request a refund. The Gateway uses the NONE authorizer, so anyone with the URL can call initiate_refund. The agent passes a customer_id, but the refund Lambda doesn't check who owns the order. I'd use JWT authorization and have the Lambda verify that the order belongs to the signed-in customer before approving a refund.

In Test 3, the agent also added a sentence it couldn't support with the catalog. I'd require it to cite the catalog text it used and log answers without a source so the team can review them.
