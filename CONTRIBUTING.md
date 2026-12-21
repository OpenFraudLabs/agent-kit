# Contributing to the OpenFraudLabs Agent Kit

Thank you for helping. A few simple rules keep the kit trustworthy.

## Before you start

- Open an issue to discuss anything larger than a small fix.
- Keep the core free of third-party dependencies. Optional extras are fine.
- Never put real customer data, account numbers, card numbers or API keys in code, tests or issues. Use made-up examples.

## Making a change

1. Fork the repository and create a branch.
2. Add or update tests for your change.
3. Run `pytest` and make sure everything passes.
4. Open a pull request that explains what changed and why.

## Contributor agreement

Before your first contribution can be merged, you will be asked to sign the
OpenFraudLabs Contributor Licence Agreement ([CLA.md](CLA.md)). It confirms that
you have the right to contribute the code and lets OPENFRAUDLABS LIMITED
distribute it under the project licence. You keep the copyright in your work.

## Standards

- Plain, readable Python with type hints.
- Explanations and error messages in plain English.
- Anything that moves money, changes records or sends data out must go through the `Policy` and the `AuditLog`.
