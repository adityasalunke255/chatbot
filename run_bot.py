from interjob_bot import InterJobBot
import colorama
from colorama import Fore, Style

# Setup colors for Windows terminal
colorama.init(autoreset=True)

def main():
    print(Fore.CYAN + "\n==========================================")
    print(Fore.CYAN + "   INTERJOB ENTERPRISE BOT (OFFLINE)      ")
    print(Fore.CYAN + "==========================================")
    
    # Load the bot
    try:
        bot = InterJobBot()
    except Exception as e:
        print(Fore.RED + f"Error starting bot: {e}")
        return

    print(Fore.YELLOW + "\nType 'quit' to exit.")
    print("-" * 40)

    while True:
        try:
            # Get User Input
            user_input = input(Fore.GREEN + "You: " + Style.RESET_ALL).strip()
            
            if user_input.lower() in ["quit", "exit"]:
                print(Fore.CYAN + "Shutting down system. Goodbye!")
                break
            
            if not user_input:
                continue
                
            # Run Chat
            bot.chat(user_input)

        except KeyboardInterrupt:
            print("\nForce Quit.")
            break

if __name__ == "__main__":
    main()