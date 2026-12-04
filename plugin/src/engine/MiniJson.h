#pragma once

#include <cctype>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace semantifx::json
{
struct Value;
using Object = std::map<std::string, Value>;
using Array = std::vector<Value>;

struct Value
{
    using Storage = std::variant<std::nullptr_t, bool, double, std::string, Array, Object>;
    Storage data { nullptr };

    bool isNull() const noexcept { return std::holds_alternative<std::nullptr_t> (data); }
    bool isBool() const noexcept { return std::holds_alternative<bool> (data); }
    bool isNumber() const noexcept { return std::holds_alternative<double> (data); }
    bool isString() const noexcept { return std::holds_alternative<std::string> (data); }
    bool isArray() const noexcept { return std::holds_alternative<Array> (data); }
    bool isObject() const noexcept { return std::holds_alternative<Object> (data); }

    bool asBool() const { return std::get<bool> (data); }
    double asNumber() const { return std::get<double> (data); }
    const std::string& asString() const { return std::get<std::string> (data); }
    const Array& asArray() const { return std::get<Array> (data); }
    const Object& asObject() const { return std::get<Object> (data); }

    bool contains (const std::string& key) const
    {
        if (! isObject())
            return false;
        const auto& obj = asObject();
        return obj.find (key) != obj.end();
    }

    const Value& at (const std::string& key) const
    {
        return asObject().at (key);
    }
};

class Parser
{
public:
    explicit Parser (std::string_view input) : src (input) {}

    Value parse()
    {
        skipWhitespace();
        Value val = parseValue();
        skipWhitespace();
        if (pos != src.size())
            throw std::runtime_error ("Unexpected trailing characters in JSON");
        return val;
    }

private:
    void skipWhitespace() noexcept
    {
        while (pos < src.size() && std::isspace (static_cast<unsigned char> (src[pos])))
            ++pos;
    }

    char peek() const
    {
        if (pos >= src.size())
            throw std::runtime_error ("Unexpected end of JSON");
        return src[pos];
    }

    char get()
    {
        const char ch = peek();
        ++pos;
        return ch;
    }

    Value parseValue()
    {
        skipWhitespace();
        const char ch = peek();
        if (ch == '{')
            return parseObject();
        if (ch == '[')
            return parseArray();
        if (ch == '"')
            return Value { parseString() };
        if (ch == 't')
            return parseLiteral ("true", Value { true });
        if (ch == 'f')
            return parseLiteral ("false", Value { false });
        if (ch == 'n')
            return parseLiteral ("null", Value { nullptr });
        if (ch == '-' || std::isdigit (static_cast<unsigned char> (ch)))
            return Value { parseNumber() };
        throw std::runtime_error ("Invalid JSON token");
    }

    Value parseLiteral (std::string_view lit, Value result)
    {
        if (src.substr (pos, lit.size()) != lit)
            throw std::runtime_error ("Invalid JSON literal");
        pos += lit.size();
        return result;
    }

    std::string parseString()
    {
        if (get() != '"')
            throw std::runtime_error ("Expected opening quote");
        std::string out;
        while (pos < src.size())
        {
            const char ch = get();
            if (ch == '"')
                return out;
            if (ch == '\\')
            {
                const char esc = get();
                switch (esc)
                {
                    case '"': out.push_back ('"'); break;
                    case '\\': out.push_back ('\\'); break;
                    case '/': out.push_back ('/'); break;
                    case 'b': out.push_back ('\b'); break;
                    case 'f': out.push_back ('\f'); break;
                    case 'n': out.push_back ('\n'); break;
                    case 'r': out.push_back ('\r'); break;
                    case 't': out.push_back ('\t'); break;
                    case 'u':
                    {
                        auto parseHex4 = [&]() -> unsigned int
                        {
                            unsigned int code = 0;
                            for (int i = 0; i < 4; ++i)
                            {
                                const char h = get();
                                code <<= 4u;
                                if (h >= '0' && h <= '9')
                                    code |= static_cast<unsigned int> (h - '0');
                                else if (h >= 'a' && h <= 'f')
                                    code |= static_cast<unsigned int> (10 + h - 'a');
                                else if (h >= 'A' && h <= 'F')
                                    code |= static_cast<unsigned int> (10 + h - 'A');
                                else
                                    throw std::runtime_error ("Invalid hex escape in JSON string");
                            }
                            return code;
                        };
                        unsigned int cp = parseHex4();
                        if (cp >= 0xD800u && cp <= 0xDBFFu && pos + 1 < src.size()
                            && src[pos] == '\\' && src[pos + 1] == 'u')
                        {
                            pos += 2;
                            const unsigned int low = parseHex4();
                            if (low >= 0xDC00u && low <= 0xDFFFu)
                                cp = 0x10000u + (((cp - 0xD800u) << 10u) | (low - 0xDC00u));
                        }
                        if (cp <= 0x7Fu)
                        {
                            out.push_back (static_cast<char> (cp));
                        }
                        else if (cp <= 0x7FFu)
                        {
                            out.push_back (static_cast<char> (0xC0u | (cp >> 6u)));
                            out.push_back (static_cast<char> (0x80u | (cp & 0x3Fu)));
                        }
                        else if (cp <= 0xFFFFu)
                        {
                            out.push_back (static_cast<char> (0xE0u | (cp >> 12u)));
                            out.push_back (static_cast<char> (0x80u | ((cp >> 6u) & 0x3Fu)));
                            out.push_back (static_cast<char> (0x80u | (cp & 0x3Fu)));
                        }
                        else
                        {
                            out.push_back (static_cast<char> (0xF0u | (cp >> 18u)));
                            out.push_back (static_cast<char> (0x80u | ((cp >> 12u) & 0x3Fu)));
                            out.push_back (static_cast<char> (0x80u | ((cp >> 6u) & 0x3Fu)));
                            out.push_back (static_cast<char> (0x80u | (cp & 0x3Fu)));
                        }
                        break;
                    }
                    default: throw std::runtime_error ("Unsupported escape in JSON string");
                }
            }
            else
            {
                out.push_back (ch);
            }
        }
        throw std::runtime_error ("Unterminated JSON string");
    }

    double parseNumber()
    {
        const std::size_t start = pos;
        if (src[pos] == '-')
            ++pos;
        while (pos < src.size() && std::isdigit (static_cast<unsigned char> (src[pos])))
            ++pos;
        if (pos < src.size() && src[pos] == '.')
        {
            ++pos;
            while (pos < src.size() && std::isdigit (static_cast<unsigned char> (src[pos])))
                ++pos;
        }
        if (pos < src.size() && (src[pos] == 'e' || src[pos] == 'E'))
        {
            ++pos;
            if (pos < src.size() && (src[pos] == '+' || src[pos] == '-'))
                ++pos;
            while (pos < src.size() && std::isdigit (static_cast<unsigned char> (src[pos])))
                ++pos;
        }
        const std::string token (src.substr (start, pos - start));
        char* end = nullptr;
        const double num = std::strtod (token.c_str(), &end);
        if (end == token.c_str() || *end != '\0')
            throw std::runtime_error ("Invalid JSON number: " + token);
        return num;
    }

    Value parseArray()
    {
        if (get() != '[')
            throw std::runtime_error ("Expected '['");
        Array arr;
        skipWhitespace();
        if (peek() == ']')
        {
            ++pos;
            return Value { std::move (arr) };
        }
        while (true)
        {
            arr.push_back (parseValue());
            skipWhitespace();
            const char ch = get();
            if (ch == ']')
                break;
            if (ch != ',')
                throw std::runtime_error ("Expected ',' or ']' in JSON array");
        }
        return Value { std::move (arr) };
    }

    Value parseObject()
    {
        if (get() != '{')
            throw std::runtime_error ("Expected '{'");
        Object obj;
        skipWhitespace();
        if (peek() == '}')
        {
            ++pos;
            return Value { std::move (obj) };
        }
        while (true)
        {
            skipWhitespace();
            std::string key = parseString();
            skipWhitespace();
            if (get() != ':')
                throw std::runtime_error ("Expected ':' in JSON object");
            Value val = parseValue();
            obj.emplace (std::move (key), std::move (val));
            skipWhitespace();
            const char ch = get();
            if (ch == '}')
                break;
            if (ch != ',')
                throw std::runtime_error ("Expected ',' or '}' in JSON object");
        }
        return Value { std::move (obj) };
    }

    std::string_view src;
    std::size_t pos {};
};

inline Value parse (std::string_view text)
{
    return Parser (text).parse();
}
}
