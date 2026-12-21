# The public build runs only on a Simulated lab

The public Desk talks to the Lab only through a backend interface, and the only backend in this repo is a Simulated lab driven by versioned Scenario files. We chose this over connecting to the real rack for two reasons. First, a public service must never expose real infrastructure. Second, the same Scenarios have to be the reproducible world for the eval suite, which needs the Lab to be fixed and known for every task. A real-rack backend, if one is ever written, lives outside this repo.
