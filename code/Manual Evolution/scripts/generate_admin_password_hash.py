from getpass import getpass

from werkzeug.security import generate_password_hash


def main():
    password = getpass("Researcher password: ")
    confirmation = getpass("Confirm password: ")
    if not password or password != confirmation:
        raise SystemExit("Passwords do not match or are empty.")
    print("\nSet HUMAN_EVAL_ADMIN_PASSWORD_HASH to:\n")
    print(generate_password_hash(password))


if __name__ == "__main__":
    main()
