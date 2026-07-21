"""Small reusable Pygame controls."""

from dataclasses import dataclass

import pygame

from . import theme


@dataclass(slots=True)
class Button:
    """A compact mouse-target button with a consistent visual state."""

    rect: pygame.Rect
    label: str
    accent: bool = False
    enabled: bool = True

    def contains(self, position: tuple[int, int]) -> bool:
        return self.enabled and self.rect.collidepoint(position)

    def draw(
        self,
        surface: pygame.Surface,
        font: pygame.font.Font,
        mouse_position: tuple[int, int] | None = None,
    ) -> None:
        hovered = self.contains(mouse_position) if mouse_position is not None else False
        if not self.enabled:
            fill = theme.SURFACE
            text_color = theme.TEXT_MUTED
        elif self.accent:
            fill = theme.ACCENT_HOVER if hovered else theme.ACCENT
            text_color = theme.TEXT
        else:
            fill = theme.SURFACE_RAISED if hovered else theme.SURFACE
            text_color = theme.TEXT

        pygame.draw.rect(surface, fill, self.rect, border_radius=10)
        if not self.accent:
            pygame.draw.rect(surface, theme.BORDER, self.rect, width=1, border_radius=10)
        label = font.render(self.label, True, text_color)
        surface.blit(label, label.get_rect(center=self.rect.center))


@dataclass(slots=True)
class Selector:
    """A compact labelled value control cycled by the application."""

    rect: pygame.Rect
    label: str
    value: str
    enabled: bool = True

    def contains(self, position: tuple[int, int]) -> bool:
        return self.enabled and self.rect.collidepoint(position)

    def draw(
        self,
        surface: pygame.Surface,
        label_font: pygame.font.Font,
        value_font: pygame.font.Font,
        mouse_position: tuple[int, int] | None = None,
    ) -> None:
        hovered = self.contains(mouse_position) if mouse_position is not None else False
        fill = theme.SURFACE_RAISED if hovered and self.enabled else theme.SURFACE
        text_color = theme.TEXT if self.enabled else theme.TEXT_MUTED
        pygame.draw.rect(surface, fill, self.rect, border_radius=9)
        pygame.draw.rect(surface, theme.BORDER, self.rect, width=1, border_radius=9)
        label = label_font.render(self.label.upper(), True, theme.TEXT_MUTED)
        value = value_font.render(self.value, True, text_color)
        surface.blit(label, (self.rect.left + 10, self.rect.top + 5))
        surface.blit(value, (self.rect.left + 10, self.rect.top + 19))
        if self.enabled:
            chevron = value_font.render("›", True, theme.TEXT_MUTED)
            surface.blit(
                chevron,
                chevron.get_rect(midright=(self.rect.right - 8, self.rect.centery + 5)),
            )
