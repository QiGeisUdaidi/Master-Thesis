# Run the GUI evaluation app locally

## First-time setup

Install Python 3.12. Open PowerShell in the folder containing `app.py` and run the following commands.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Start the application

Use a PowerShell session with `DATABASE_URL` unset to use the included SQLite database. Run these commands from the project folder.

```powershell
.\.venv\Scripts\python.exe scripts\init_database.py --apply
.\.venv\Scripts\python.exe app.py
```

Open [the evaluation page](http://127.0.0.1:5000/) and sign in with your assigned evaluator ID and PIN. On subsequent runs, only the `app.py` command is needed.

## Start the isolated test server

To try the application with the included test database, run this command instead.

```powershell
.\.venv\Scripts\python.exe test_environment\start_test_server.py
```

Open [the test page](http://127.0.0.1:5058/).

