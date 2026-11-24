# Στιγμιότυπα του graph (για την παρουσίαση)

Κάθε αρχείο είναι το σχήμα του graph τη στιγμή που άλλαξε, βγαλμένο από τον κώδικα με
`uv run python -m app.graph.draw_graph NN-τι-άλλαξε`. Τα παλιά δεν σβήνονται: η σειρά δείχνει
πώς χτίστηκε ο graph. PNG offline: `npx -y @mermaid-js/mermaid-cli -i X.mmd -o X.png`.

| Αρχείο | Τι προστέθηκε και γιατί |
|---|---|
| `01-s2-skeleton.mmd` | S2 Βήμα 1: όλα τα nodes στη σειρά (intake → … → report) και το `refuse`. Μόνο ένα route (intake → clarify ή refuse): εκτός θέματος = άρνηση από κώδικα. |
